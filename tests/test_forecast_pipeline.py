"""Unit test untuk pipeline regresi, CLI, dan aplikasi Streamlit."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from land_forecast_pipeline import (
    DEFAULT_DATASET_PATH,
    MIN_TUBES_SAMPLES,
    MODEL_LOG_LINEAR,
    MODEL_MULTIPLE_LINEAR,
    MODEL_ORDER,
    MODEL_SIMPLE_LINEAR,
    PRIMARY_MODEL_NAME,
    load_and_clean_dataset,
    project_land_horizon,
    train_and_evaluate_models,
)
from run_forecast import save_projection_plot, save_validation_plot
from validasi_tambahan import evaluate_baselines_and_models, evaluate_walk_forward


class TestLandForecastPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = train_and_evaluate_models(DEFAULT_DATASET_PATH)

    def test_chronological_split_min_100_samples_and_pure_regression(self) -> None:
        self.assertEqual(DEFAULT_DATASET_PATH.name, "Tabel_Bab_Data_BumiPrice_Bandung.xlsx")
        self.assertEqual(DEFAULT_DATASET_PATH.parent.name.lower(), "datafix")
        self.assertEqual(self.bundle.audit["clean_rows"], 160)
        self.assertGreaterEqual(self.bundle.audit["clean_rows"], MIN_TUBES_SAMPLES)
        self.assertTrue(self.bundle.audit["meets_min_100_samples"])
        self.assertLess(
            int(self.bundle.train_df["tahun"].max()),
            int(self.bundle.test_df["tahun"].min()),
        )
        self.assertEqual(len(self.bundle.models), 4)
        self.assertEqual(list(self.bundle.models.keys()), MODEL_ORDER)
        self.assertEqual(PRIMARY_MODEL_NAME, MODEL_LOG_LINEAR)

        for name, est in self.bundle.models.items():
            cls_text = repr(est).lower()
            self.assertNotIn("randomforest", cls_text, f"Non-regression model found in {name}")

    def test_metrics_and_primary_model_accuracy(self) -> None:
        expected_keys = {"MSE", "RMSE", "MAE", "R2"}
        for name in MODEL_ORDER:
            res = self.bundle.results[name]
            self.assertEqual(set(res["train_metrics"].keys()), expected_keys)
            self.assertEqual(set(res["test_metrics"].keys()), expected_keys)
            self.assertIn("status_generalisasi", res)
            self.assertAlmostEqual(
                res["test_metrics"]["RMSE"],
                math.sqrt(res["test_metrics"]["MSE"]),
                delta=0.01,
            )

        self.assertGreater(self.bundle.results[MODEL_LOG_LINEAR]["test_metrics"]["R2"], 0.90)
        self.assertGreater(
            self.bundle.results[MODEL_MULTIPLE_LINEAR]["test_metrics"]["R2"],
            self.bundle.results[MODEL_SIMPLE_LINEAR]["test_metrics"]["R2"],
        )

    def test_minimal_manual_csv_without_optional_macro_columns(self) -> None:
        minimal_df = pd.DataFrame(
            [
                {"tahun": y, "kecamatan": k, "harga_per_m2_juta": (2.0 if k == "Dago" else 1.0) * (1.07 ** (y - 2015))}
                for y in range(2015, 2025)
                for k in ("Dago", "Cibiru")
            ]
        )
        clean_df, audit, _, _ = load_and_clean_dataset(minimal_df)
        self.assertEqual(len(clean_df), 20)
        self.assertFalse(audit["meets_min_100_samples"])
        self.assertEqual(len(audit["added_default_macro_cols"]), 5)

        mini_bundle = train_and_evaluate_models(minimal_df)
        proj = project_land_horizon(mini_bundle, "Dago", luas_tanah_m2=100, buy_year=2025, horizons=[10, 100])
        self.assertEqual(len(proj["projection_df"]), 3)

    def test_long_horizon_100_years_and_inflation_math(self) -> None:
        proj_low_inf = project_land_horizon(
            self.bundle,
            kecamatan="Dago",
            luas_tanah_m2=150.0,
            buy_year=2026,
            horizons=[0, 10, 50, 100],
            custom_buy_price_per_m2_juta=20.0,
            macro_overrides={"inflasi_persen": 2.5},
        )
        proj_high_inf = project_land_horizon(
            self.bundle,
            kecamatan="Dago",
            luas_tanah_m2=150.0,
            buy_year=2026,
            horizons=[0, 10, 50, 100],
            custom_buy_price_per_m2_juta=20.0,
            macro_overrides={"inflasi_persen": 5.5},
        )

        df_low = proj_low_inf["projection_df"]
        df_high = proj_high_inf["projection_df"]

        self.assertAlmostEqual(float(df_low.iloc[0]["Total Nilai Nominal (Jt Rp)"]), 3000.0, places=2)
        self.assertAlmostEqual(float(df_low.iloc[0]["Total Nilai Riil Daya Beli Kini (Jt Rp)"]), 3000.0, places=2)

        row_100_low = df_low[df_low["Horizon (+Tahun)"] == 100].iloc[0]
        expected_real_100 = float(row_100_low["Total Nilai Nominal (Jt Rp)"]) / (1.025 ** 100)
        self.assertAlmostEqual(
            float(row_100_low["Total Nilai Riil Daya Beli Kini (Jt Rp)"]),
            expected_real_100,
            delta=expected_real_100 * 0.01,
        )

        row_100_high = df_high[df_high["Horizon (+Tahun)"] == 100].iloc[0]
        self.assertGreater(
            float(row_100_high["Total Nilai Nominal (Jt Rp)"]),
            float(row_100_low["Total Nilai Nominal (Jt Rp)"]) * 5.0,
        )

        comp_df = proj_low_inf["model_comparison_df"]
        self.assertGreater(
            float(comp_df.iloc[-1][MODEL_LOG_LINEAR]),
            float(comp_df.iloc[-1][MODEL_SIMPLE_LINEAR]) * 2.0,
        )

    def test_plots_and_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            csv_out = tmp_path / "out_proj.csv"
            proj = project_land_horizon(self.bundle, "Antapani", 120.0, 2026, [5, 25, 100])
            plot_file = save_projection_plot(self.bundle, proj, tmp_path / "chart.png")
            val_file = save_validation_plot(self.bundle, tmp_path / "val.png")
            self.assertTrue(plot_file.exists())
            self.assertTrue(val_file.exists())
            self.assertGreater(plot_file.stat().st_size, 5000)
            self.assertGreater(val_file.stat().st_size, 5000)

            proc = subprocess.run(
                [
                    sys.executable,
                    "run_forecast.py",
                    "--kecamatan",
                    "Antapani",
                    "--luas",
                    "120",
                    "--tahun-beli",
                    "2026",
                    "--horizon",
                    "5",
                    "50",
                    "100",
                    "--inflasi",
                    "3.5",
                    "--output-csv",
                    str(csv_out),
                    "--non-interactive",
                ],
                cwd=Path(__file__).resolve().parent.parent,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("PERBANDINGAN BELI SEKARANG vs MASA DEPAN", proc.stdout)
            self.assertIn("MEMENUHI (>= 100)", proc.stdout)
            self.assertTrue(csv_out.exists())

    def test_streamlit_app_renders_without_exception(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Streamlit exception: {at.exception}")
        self.assertEqual(len(at.tabs), 4)

        at.text_input(key="glossary_search").set_value("CAGR").run()
        self.assertEqual(len(at.exception), 0, f"Glossary search exception: {at.exception}")

    def test_additional_baseline_and_walk_forward_validation(self) -> None:
        base_df = evaluate_baselines_and_models(DEFAULT_DATASET_PATH)
        self.assertEqual(len(base_df), 7)
        wf_df = evaluate_walk_forward(DEFAULT_DATASET_PATH)
        self.assertEqual(len(wf_df), 5)

        proc = subprocess.run(
            [sys.executable, "validasi_tambahan.py"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("EVALUASI MODEL VS BASELINE", proc.stdout)
        self.assertIn("EVALUASI WALK-FORWARD", proc.stdout)


if __name__ == "__main__":
    unittest.main()
