"""Validasi tambahan: perbandingan baseline sederhana dan evaluasi walk-forward 2018-2022."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from land_forecast_pipeline import (
    DEFAULT_DATASET_PATH,
    MODEL_ORDER,
    _predict_nominal_from_model,
    fit_four_models,
    load_and_clean_dataset,
    train_and_evaluate_models,
)


def _calc_row(label: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "Model / Baseline": label,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3),
    }


def evaluate_baselines_and_models(dataset_path=DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Membandingkan 3 baseline terhadap 4 model regresi pada data uji 2023-2025."""
    bundle = train_and_evaluate_models(dataset_path)
    y_train = bundle.train_df["harga_per_m2_juta"].to_numpy()
    y_test = bundle.test_df["harga_per_m2_juta"].to_numpy()

    pred_global_mean = np.full_like(y_test, float(y_train.mean()), dtype=float)
    kec_mean_map = bundle.train_df.groupby("kecamatan")["harga_per_m2_juta"].mean().to_dict()
    pred_kec_mean = bundle.test_df["kecamatan"].map(kec_mean_map).to_numpy(dtype=float)

    last_train_year = int(bundle.train_df["tahun"].max())
    naive_map = (
        bundle.train_df[bundle.train_df["tahun"] == last_train_year]
        .set_index("kecamatan")["harga_per_m2_juta"]
        .to_dict()
    )
    pred_naive = bundle.test_df["kecamatan"].map(naive_map).to_numpy(dtype=float)

    rows = [
        _calc_row("Baseline: rata-rata latih", y_test, pred_global_mean),
        _calc_row("Baseline: rata-rata per wilayah", y_test, pred_kec_mean),
        _calc_row(f"Baseline naif (harga {last_train_year})", y_test, pred_naive),
    ]
    for model_name in MODEL_ORDER:
        rows.append(_calc_row(model_name, y_test, bundle.results[model_name]["y_test_pred"]))

    return pd.DataFrame(rows)


def evaluate_walk_forward(
    dataset_path=DEFAULT_DATASET_PATH,
    eval_years: List[int] | None = None,
) -> pd.DataFrame:
    """Evaluasi ekspansif (walk-forward) satu tahun ke depan tanpa data tahun sesudahnya."""
    clean_df, _, _, _ = load_and_clean_dataset(dataset_path)
    years = eval_years or [2018, 2019, 2020, 2021, 2022]

    fold_rmses: Dict[str, List[float]] = {name: [] for name in MODEL_ORDER + ["Baseline naif (tahun t-1)"]}
    for test_year in years:
        train_df = clean_df[clean_df["tahun"] < test_year].copy()
        test_df = clean_df[clean_df["tahun"] == test_year].copy()
        y_true = test_df["harga_per_m2_juta"].to_numpy()
        inf_test = test_df["indeks_inflasi_kumulatif"].to_numpy()

        prev_map = (
            train_df[train_df["tahun"] == test_year - 1]
            .set_index("kecamatan")["harga_per_m2_juta"]
            .to_dict()
        )
        p_naive = test_df["kecamatan"].map(prev_map).to_numpy(dtype=float)
        fold_rmses["Baseline naif (tahun t-1)"].append(float(np.sqrt(mean_squared_error(y_true, p_naive))))

        fitted = fit_four_models(train_df)
        for name in MODEL_ORDER:
            pred = _predict_nominal_from_model(name, fitted[name], test_df, inf_test)
            fold_rmses[name].append(float(np.sqrt(mean_squared_error(y_true, pred))))

    rows = [
        {
            "Model / Baseline": name,
            "RMSE Mean": round(float(np.mean(vals)), 3),
            "RMSE Std": round(float(np.std(vals, ddof=0)), 3),
            "Rentang Tahun": f"{years[0]}–{years[-1]}",
        }
        for name, vals in fold_rmses.items()
    ]
    return pd.DataFrame(rows)


def main() -> None:
    print("=== [1] EVALUASI MODEL VS BASELINE (UNSEEN TEST 2023-2025) ===")
    print(evaluate_baselines_and_models().to_string(index=False))

    print("\n=== [2] EVALUASI WALK-FORWARD (EXPANSIVE WINDOW 2018-2022) ===")
    print(evaluate_walk_forward().to_string(index=False))


if __name__ == "__main__":
    main()
