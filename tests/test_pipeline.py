"""Unit test untuk memverifikasi generator data, pipeline 4 model regresi, dan aplikasi Streamlit."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from generate_data import KECAMATAN_PROFILES, generate_bandung_dataset
from model_pipeline import (
    DEFAULT_DATASET_PATH,
    MODEL_MULTIPLE,
    MODEL_ORDER,
    MODEL_POLY,
    MODEL_SIMPLE,
    MODEL_SVR,
    PRIMARY_MODEL_NAME,
    REQUIRED_COLUMNS,
    compute_metrics,
    load_and_clean_dataset,
    predict_property,
    train_and_evaluate_all,
)


class TestBumiPriceRevised(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = train_and_evaluate_all(DEFAULT_DATASET_PATH)

    def test_dataset_schema_and_minimum_rows(self) -> None:
        df = pd.read_csv(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(len(df), 150)
        self.assertEqual(list(df.columns), REQUIRED_COLUMNS)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertTrue(set(df["kecamatan"].unique()).issubset(set(KECAMATAN_PROFILES.keys())))

        tanah = df[df["luas_bangunan"] == 0]
        self.assertGreater(len(tanah), 0)
        self.assertTrue((tanah["kamar_tidur"] == 0).all())
        self.assertTrue((tanah["kamar_mandi"] == 0).all())

    def test_generator_enforces_min_150_rows(self) -> None:
        with self.assertRaises(ValueError):
            generate_bandung_dataset(n_rows=100)

    def test_strictly_4_allowed_models_and_80_20_split(self) -> None:
        self.assertEqual(len(self.bundle.models), 4)
        self.assertEqual(list(self.bundle.models.keys()), MODEL_ORDER)
        self.assertEqual(PRIMARY_MODEL_NAME, MODEL_MULTIPLE)

        # Pastikan tidak ada model terlarang (Ridge/Lasso/RF/XGB/NN)
        for name, est in self.bundle.models.items():
            cls_text = repr(est).lower()
            for forbidden in ("ridge", "lasso", "randomforest", "xgboost", "mlp"):
                self.assertNotIn(forbidden, cls_text, f"Algoritma terlarang ditemukan pada {name}")

        total = len(self.bundle.df_clean)
        self.assertEqual(len(self.bundle.X_train), int(round(total * 0.8)))
        self.assertEqual(len(self.bundle.X_test), total - len(self.bundle.X_train))

    def test_strictly_4_metrics_and_5_fold_cv(self) -> None:
        expected_keys = {"MSE", "RMSE", "MAE", "R2"}
        for name in MODEL_ORDER:
            res = self.bundle.results[name]
            self.assertEqual(set(res["train_metrics"].keys()), expected_keys)
            self.assertEqual(set(res["test_metrics"].keys()), expected_keys)
            self.assertEqual(len(res["cv_metrics"]["fold_r2"]), 5)
            self.assertAlmostEqual(
                res["test_metrics"]["RMSE"],
                math.sqrt(res["test_metrics"]["MSE"]),
                delta=0.05,
            )

        # Model utama (Regresi Linier Berganda) wajib jauh lebih akurat daripada Linier Sederhana
        self.assertGreater(
            self.bundle.results[MODEL_MULTIPLE]["test_metrics"]["R2"],
            self.bundle.results[MODEL_SIMPLE]["test_metrics"]["R2"] + 0.30,
        )

    def test_exact_linear_equations_and_predictions(self) -> None:
        pred_dago = predict_property(self.bundle, "Dago", 200, 180, 4, 3)
        pred_antapani = predict_property(self.bundle, "Antapani", 120, 95, 3, 2)
        pred_cibiru_tanah = predict_property(self.bundle, "Cibiru", 150, 0, 5, 4)

        self.assertEqual(pred_cibiru_tanah["input"]["kamar_tidur"], 0)
        self.assertEqual(pred_cibiru_tanah["input"]["kamar_mandi"], 0)
        self.assertGreater(pred_dago["primary_prediction_juta"], pred_antapani["primary_prediction_juta"])
        self.assertGreater(pred_antapani["primary_prediction_juta"], pred_cibiru_tanah["primary_prediction_juta"])

        # Verifikasi persamaan Regresi Linier Sederhana: y = b0 + b1 * luas_tanah
        eq_s = self.bundle.simple_equation
        expected_simple = round(eq_s["b0"] + eq_s["b1"] * 200.0, 2)
        self.assertAlmostEqual(pred_dago["all_predictions_juta"][MODEL_SIMPLE], expected_simple, delta=0.1)

        # Verifikasi persamaan Regresi Linier Berganda: sum(kontribusi) == primary_prediction
        total_contrib = float(pred_dago["multiple_breakdown_df"]["Kontribusi (Juta Rp)"].sum())
        self.assertAlmostEqual(pred_dago["primary_prediction_juta"], total_contrib, delta=0.2)

        with self.assertRaises(ValueError):
            predict_property(self.bundle, "Dago", 0, 100, 2, 1)

    def test_corrupted_csv_resilience(self) -> None:
        base_df = generate_bandung_dataset(n_rows=150, seed=99)
        bad_rows = pd.DataFrame(
            [
                {"kecamatan": " Dago ", "luas_tanah": -10, "luas_bangunan": 0, "kamar_tidur": 0, "kamar_mandi": 0, "harga_juta": 500},
                {"kecamatan": None, "luas_tanah": 120, "luas_bangunan": 90, "kamar_tidur": 3, "kamar_mandi": 2, "harga_juta": 1500},
                {"kecamatan": "Antapani", "luas_tanah": 100, "luas_bangunan": 80, "kamar_tidur": 2, "kamar_mandi": 1, "harga_juta": np.nan},
            ]
        )
        dirty_df = pd.concat([base_df, bad_rows], ignore_index=True)
        clean_df, audit = load_and_clean_dataset(dirty_df)
        self.assertEqual(audit["dropped_invalid_rows"], 3)
        self.assertEqual(len(clean_df), 150)

    def test_streamlit_app_renders_without_exception(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Streamlit exception: {at.exception}")
        self.assertEqual(len(at.tabs), 3)


if __name__ == "__main__":
    unittest.main()
