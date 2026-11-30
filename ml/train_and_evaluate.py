"""Pipeline pelatihan, validasi, dan evaluasi model regresi BumiPrice.

Melakukan:
1. Pemuatan & audit kualitas data (data/bandung_property.csv).
2. Pemisahan train-test 80:20 (stratified) SEBELUM fitting preprocessor untuk mencegah data leakage.
3. Pelatihan 3 algoritma regresi wajib (tanpa black-box):
   - Multiple Linear Regression (Baseline utama)
   - Polynomial Regression (Degree 2 pada fitur numerik)
   - Ridge Regression (Regularisasi L2 dengan RidgeCV)
   Serta pembanding naif (DummyRegressor mean).
4. Evaluasi komprehensif (R2, MAE, RMSE, MAPE, 5-Fold CV, residual analysis, slice analysis).
5. Penyimpanan artefak model (.joblib), metrik terstruktur (metrics.json), dan 5 grafik PNG.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "bandung_property.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"

NUMERIC_FEATURES = ["luas_tanah_m2", "luas_bangunan_m2", "kamar_tidur", "kamar_mandi"]
CATEGORICAL_FEATURES = ["kecamatan", "sertifikat", "tipe_properti"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "harga_rp"

NUMERIC_LABELS_ID = {
    "luas_tanah_m2": "Luas Tanah (m²)",
    "luas_bangunan_m2": "Luas Bangunan (m²)",
    "kamar_tidur": "Kamar Tidur",
    "kamar_mandi": "Kamar Mandi",
}


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung R2, MAE, RMSE, dan MAPE (%)."""
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    safe_true = np.where(np.abs(y_true) < 1e-9, 1.0, y_true)
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100.0)
    return {
        "r2": round(r2, 6),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 4),
    }


def build_linear_preprocessor() -> ColumnTransformer:
    """Membuat preprocessor standar (Imputasi + StandardScaler + OneHotEncoder)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=True,
    )


def build_poly_preprocessor() -> ColumnTransformer:
    """Membuat preprocessor polinomial derajat 2 khusus fitur numerik + OneHot kategorikal."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=True,
    )


def humanize_feature_name(raw_name: str) -> str:
    """Mengubah nama fitur output ColumnTransformer menjadi label bahasa Indonesia yang rapi."""
    if raw_name.startswith("num__"):
        token = raw_name[len("num__") :]
        if token in NUMERIC_LABELS_ID:
            return NUMERIC_LABELS_ID[token]

        # Tangani suku polinomial seperti "luas_tanah_m2^2" atau "luas_tanah_m2 luas_bangunan_m2"
        if "^2" in token:
            base = token.replace("^2", "")
            short_base = NUMERIC_LABELS_ID.get(base, base).replace(" (m²)", "")
            return f"{short_base}²"

        parts = token.split(" ")
        if len(parts) == 2:
            left = NUMERIC_LABELS_ID.get(parts[0], parts[0]).replace(" (m²)", "")
            right = NUMERIC_LABELS_ID.get(parts[1], parts[1]).replace(" (m²)", "")
            return f"{left} × {right}"
        return token

    if raw_name.startswith("cat__"):
        token = raw_name[len("cat__") :]
        for col, prefix_label in [
            ("kecamatan_", "Kecamatan: "),
            ("sertifikat_", "Sertifikat: "),
            ("tipe_properti_", "Tipe: "),
        ]:
            if token.startswith(col):
                return f"{prefix_label}{token[len(col):]}"
        return token

    return re.sub(r"^(num|cat)__", "", raw_name)


def extract_coefficients(
    pipeline: Pipeline, is_polynomial: bool
) -> Tuple[float, List[Dict[str, Any]]]:
    """Mengekstrak intercept dan daftar koefisien fitur terurut berdasarkan magnitudo absolut."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    feature_names = list(preprocessor.get_feature_names_out())
    coefs = np.asarray(regressor.coef_, dtype=float)
    intercept = float(regressor.intercept_)

    # Hitung efek per unit asli untuk fitur numerik pada model linear/ridge
    raw_unit_effects: Dict[str, float] = {}
    if not is_polynomial:
        scaler: StandardScaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        for idx, col in enumerate(NUMERIC_FEATURES):
            scale = float(scaler.scale_[idx]) if scaler.scale_[idx] != 0 else 1.0
            raw_unit_effects[f"num__{col}"] = float(coefs[idx] / scale)

    items: List[Dict[str, Any]] = []
    for raw_name, coef_val in zip(feature_names, coefs):
        items.append(
            {
                "raw_feature": raw_name,
                "label": humanize_feature_name(raw_name),
                "group": "Numerik/Interaksi" if raw_name.startswith("num__") else "Kategorikal (One-Hot)",
                "coefficient": round(float(coef_val), 2),
                "abs_coefficient": round(float(abs(coef_val)), 2),
                "direction": "positif" if coef_val >= 0 else "negatif",
                "raw_unit_effect_rp": (
                    round(raw_unit_effects[raw_name], 2)
                    if raw_name in raw_unit_effects
                    else None
                ),
            }
        )

    items.sort(key=lambda x: x["abs_coefficient"], reverse=True)
    return round(intercept, 2), items


def load_and_audit_data(csv_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Memuat dataset CSV dan menjalankan audit kualitas data."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {csv_path}. Jalankan 'python ml/generate_sample_data.py' terlebih dahulu."
        )

    raw_df = pd.read_csv(csv_path)
    missing_per_col = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    total_missing = int(sum(missing_per_col.values()))
    duplicate_count = int(raw_df.duplicated().sum())

    # Koersi tipe numerik secara aman agar nilai korup (string) tertangkap saat validasi
    work_df = raw_df.copy()
    for num_col in NUMERIC_FEATURES + [TARGET_COL]:
        work_df[num_col] = pd.to_numeric(work_df[num_col], errors="coerce")

    # Normalisasi spasi & kanonisasi label kategorikal sebelum validasi & stratifikasi
    for cat_col in CATEGORICAL_FEATURES:
        cleaned = work_df[cat_col].where(work_df[cat_col].notna(), None)
        cleaned = cleaned.map(lambda v: v.strip() if isinstance(v, str) else v)
        work_df[cat_col] = cleaned.replace("", np.nan)

    tipe_lower = work_df["tipe_properti"].astype(str).str.lower()
    work_df.loc[tipe_lower == "tanah", "tipe_properti"] = "Tanah"
    work_df.loc[tipe_lower == "rumah", "tipe_properti"] = "Rumah"

    sert_upper = work_df["sertifikat"].astype(str).str.upper()
    work_df.loc[sert_upper == "SHM", "sertifikat"] = "SHM"
    work_df.loc[sert_upper == "HGB", "sertifikat"] = "HGB"

    # Identifikasi baris tidak valid secara bisnis (termasuk label stratifikasi yang kosong)
    invalid_mask = (
        work_df[TARGET_COL].isna()
        | (work_df[TARGET_COL] <= 0)
        | work_df["luas_tanah_m2"].isna()
        | (work_df["luas_tanah_m2"] <= 0)
        | (work_df["luas_bangunan_m2"] < 0)
        | (work_df["kamar_tidur"] < 0)
        | (work_df["kamar_mandi"] < 0)
        | work_df["tipe_properti"].isna()
    )
    invalid_rows_count = int(invalid_mask.sum())
    clean_df = work_df.loc[~invalid_mask].copy()

    # Normalisasi konsistensi domain: properti bertipe Tanah tidak memiliki bangunan/kamar
    tanah_mask = clean_df["tipe_properti"] == "Tanah"
    clean_df.loc[tanah_mask, ["luas_bangunan_m2", "kamar_tidur", "kamar_mandi"]] = 0

    audit = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "dropped_invalid_rows": invalid_rows_count,
        "duplicate_rows": duplicate_count,
        "total_missing_values": total_missing,
        "missing_per_column": missing_per_col,
    }
    return clean_df, audit


def compute_slice_metrics(
    X_test: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    """Evaluasi metrik per segmen (tipe_properti dan kecamatan)."""
    slice_df = X_test.copy()
    slice_df["y_true"] = y_test
    slice_df["y_pred"] = y_pred

    by_type: List[Dict[str, Any]] = []
    for tipe, grp in slice_df.groupby("tipe_properti"):
        y_t = grp["y_true"].to_numpy(dtype=float)
        y_p = grp["y_pred"].to_numpy(dtype=float)
        if len(grp) >= 2:
            m = compute_regression_metrics(y_t, y_p)
        else:
            safe_true = np.where(np.abs(y_t) < 1e-9, 1.0, y_t)
            m = {
                "r2": None,
                "mae": round(float(mean_absolute_error(y_t, y_p)), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 2),
                "mape": round(float(np.mean(np.abs((y_t - y_p) / safe_true)) * 100.0), 4),
            }
        by_type.append({"segment": str(tipe), "count": int(len(grp)), **m})

    by_kecamatan: List[Dict[str, Any]] = []
    for kec, grp in slice_df.groupby("kecamatan"):
        y_t = grp["y_true"].to_numpy(dtype=float)
        y_p = grp["y_pred"].to_numpy(dtype=float)
        safe_true = np.where(np.abs(y_t) < 1e-9, 1.0, y_t)
        mape_val = float(np.mean(np.abs((y_t - y_p) / safe_true)) * 100.0)
        mae_val = float(mean_absolute_error(y_t, y_p))
        rmse_val = float(np.sqrt(mean_squared_error(y_t, y_p)))
        by_kecamatan.append(
            {
                "kecamatan": str(kec),
                "count": int(len(grp)),
                "mae": round(mae_val, 2),
                "rmse": round(rmse_val, 2),
                "mape": round(mape_val, 4),
            }
        )
    by_kecamatan.sort(key=lambda item: item["count"], reverse=True)

    return {"by_tipe_properti": by_type, "by_kecamatan": by_kecamatan}


def build_eda_summary(df: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    """Menyusun ringkasan Exploratory Data Analysis (EDA) untuk backend & frontend."""
    df_calc = df.copy()
    df_calc["harga_per_m2_tanah"] = df_calc["harga_rp"] / df_calc["luas_tanah_m2"]

    kec_stats = (
        df_calc.groupby("kecamatan")
        .agg(
            count=("harga_rp", "count"),
            avg_price_rp=("harga_rp", "mean"),
            median_price_rp=("harga_rp", "median"),
            min_price_rp=("harga_rp", "min"),
            max_price_rp=("harga_rp", "max"),
            avg_price_per_m2_rp=("harga_per_m2_tanah", "mean"),
            avg_luas_tanah_m2=("luas_tanah_m2", "mean"),
        )
        .reset_index()
        .sort_values("avg_price_rp", ascending=False)
    )

    kecamatan_list = [
        {
            "kecamatan": str(row["kecamatan"]),
            "count": int(row["count"]),
            "avg_price_rp": round(float(row["avg_price_rp"]), 2),
            "median_price_rp": round(float(row["median_price_rp"]), 2),
            "min_price_rp": round(float(row["min_price_rp"]), 2),
            "max_price_rp": round(float(row["max_price_rp"]), 2),
            "avg_price_per_m2_rp": round(float(row["avg_price_per_m2_rp"]), 2),
            "avg_luas_tanah_m2": round(float(row["avg_luas_tanah_m2"]), 1),
        }
        for _, row in kec_stats.iterrows()
    ]

    # Matriks korelasi fitur numerik + target (aman terhadap kolom variansi nol / NaN)
    corr_cols = NUMERIC_FEATURES + [TARGET_COL]
    corr_df = df_calc[corr_cols].corr().fillna(0.0).round(4)
    corr_vals = corr_df.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_vals, 1.0)
    corr_labels = [NUMERIC_LABELS_ID.get(c, "Harga (Rp)") for c in corr_cols]
    corr_matrix = corr_vals.tolist()

    # Histogram distribusi harga (dalam Miliar Rp)
    prices_b = df_calc["harga_rp"].to_numpy() / 1e9
    counts, bin_edges = np.histogram(prices_b, bins=12)
    histogram_bins = [
        {
            "range_label": f"{bin_edges[i]:.2f}–{bin_edges[i+1]:.2f} M",
            "bin_start_b": round(float(bin_edges[i]), 3),
            "bin_end_b": round(float(bin_edges[i + 1]), 3),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    rumah_lb = df_calc.loc[df_calc["tipe_properti"] == "Rumah", "luas_bangunan_m2"]
    avg_lb_rumah = float(rumah_lb.mean()) if len(rumah_lb) > 0 and rumah_lb.notna().any() else 0.0
    std_price = float(df_calc["harga_rp"].std()) if len(df_calc) >= 2 else 0.0
    if not np.isfinite(std_price):
        std_price = 0.0

    return {
        "audit": audit,
        "overview": {
            "total_samples": int(len(df_calc)),
            "avg_price_rp": round(float(df_calc["harga_rp"].mean()), 2),
            "median_price_rp": round(float(df_calc["harga_rp"].median()), 2),
            "min_price_rp": round(float(df_calc["harga_rp"].min()), 2),
            "max_price_rp": round(float(df_calc["harga_rp"].max()), 2),
            "std_price_rp": round(std_price, 2),
            "avg_luas_tanah_m2": round(float(df_calc["luas_tanah_m2"].mean()), 1),
            "avg_luas_bangunan_m2": round(avg_lb_rumah, 1),
        },
        "options": {
            "kecamatan": sorted([str(k) for k in df_calc["kecamatan"].unique()]),
            "sertifikat": sorted([str(s) for s in df_calc["sertifikat"].unique()]),
            "tipe_properti": sorted([str(t) for t in df_calc["tipe_properti"].unique()]),
        },
        "by_kecamatan": kecamatan_list,
        "by_tipe_properti": [
            {
                "tipe_properti": str(k),
                "count": int(len(g)),
                "avg_price_rp": round(float(g["harga_rp"].mean()), 2),
                "median_price_rp": round(float(g["harga_rp"].median()), 2),
            }
            for k, g in df_calc.groupby("tipe_properti")
        ],
        "by_sertifikat": [
            {
                "sertifikat": str(k),
                "count": int(len(g)),
                "avg_price_rp": round(float(g["harga_rp"].mean()), 2),
                "median_price_rp": round(float(g["harga_rp"].median()), 2),
            }
            for k, g in df_calc.groupby("sertifikat")
        ],
        "correlation": {
            "columns": corr_cols,
            "labels": corr_labels,
            "matrix": corr_matrix,
        },
        "price_histogram": histogram_bins,
    }


def generate_evaluation_plots(
    models_payload: Dict[str, Any],
    best_model_key: str,
    eda_summary: Dict[str, Any],
    artifacts_dir: Path,
) -> Dict[str, str]:
    """Membuat dan menyimpan 5 grafik evaluasi PNG beresolusi tinggi."""
    sns.set_theme(style="whitegrid", context="notebook")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted (3 model berdampingan)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    model_order = [
        "multiple_linear_regression",
        "polynomial_regression",
        "ridge_regression",
    ]
    for ax, key in zip(axes, model_order):
        mdata = models_payload[key]
        pts = pd.DataFrame(mdata["test_predictions"])
        actual_b = pts["actual_rp"] / 1e9
        pred_b = pts["predicted_rp"] / 1e9

        for tipe, color, marker in [("Rumah", "#0F766E", "o"), ("Tanah", "#D97706", "^")]:
            sub = pts[pts["tipe_properti"] == tipe]
            ax.scatter(
                sub["actual_rp"] / 1e9,
                sub["predicted_rp"] / 1e9,
                alpha=0.78,
                s=38,
                label=tipe,
                color=color,
                marker=marker,
                edgecolors="white",
                linewidth=0.5,
            )

        min_val = float(min(actual_b.min(), pred_b.min()))
        max_val = float(max(actual_b.max(), pred_b.max()))
        ax.plot([min_val, max_val], [min_val, max_val], "--", color="#DC2626", lw=1.6, label="Ideal (y = x)")

        tm = mdata["test_metrics"]
        badge = " [TERBAIK]" if key == best_model_key else ""
        ax.set_title(f"{mdata['display_name']}{badge}", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Harga Aktual (Miliar Rp)")
        ax.set_ylabel("Harga Prediksi (Miliar Rp)")
        ax.text(
            0.04,
            0.94,
            f"R² = {tm['r2']:.4f}\nRMSE = Rp {tm['rmse']/1e6:.1f} Jt\nMAPE = {tm['mape']:.2f}%",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Actual vs Predicted Harga Properti Bandung (Test Set 20%)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    actual_pred_path = artifacts_dir / "actual_vs_predicted.png"
    fig.savefig(actual_pred_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Residual Plot (Best Model): Residuals vs Predicted + Residual Distribution
    best_data = models_payload[best_model_key]
    best_pts = pd.DataFrame(best_data["test_predictions"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)

    pred_b = best_pts["predicted_rp"] / 1e9
    resid_m = best_pts["residual_rp"] / 1e6

    for tipe, color in [("Rumah", "#0F766E"), ("Tanah", "#D97706")]:
        sub = best_pts[best_pts["tipe_properti"] == tipe]
        ax1.scatter(
            sub["predicted_rp"] / 1e9,
            sub["residual_rp"] / 1e6,
            alpha=0.8,
            s=42,
            color=color,
            label=tipe,
            edgecolors="white",
            linewidth=0.5,
        )
    ax1.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Error = 0")
    ax1.set_title(f"Residuals vs Predicted ({best_data['display_name']})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Harga Prediksi (Miliar Rp)")
    ax1.set_ylabel("Residual: Aktual − Prediksi (Juta Rp)")
    ax1.legend(loc="upper right", fontsize=9)

    sns.histplot(resid_m, kde=True, bins=18, ax=ax2, color="#0F766E", alpha=0.65, edgecolor="white")
    ax2.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.5)
    ax2.set_title("Distribusi Residual (Test Set)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Residual (Juta Rp)")
    ax2.set_ylabel("Frekuensi Sampel")

    fig.tight_layout()
    residual_path = artifacts_dir / "residual_plot.png"
    fig.savefig(residual_path, bbox_inches="tight")
    plt.close(fig)

    # 3. Model Comparison Bar Charts (R2, RMSE, MAPE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    names = [models_payload[k]["short_name"] for k in model_order]
    r2_vals = [models_payload[k]["test_metrics"]["r2"] for k in model_order]
    cv_r2_vals = [models_payload[k]["cv_metrics"]["cv_r2_mean"] for k in model_order]
    rmse_m_vals = [models_payload[k]["test_metrics"]["rmse"] / 1e6 for k in model_order]
    mape_vals = [models_payload[k]["test_metrics"]["mape"] for k in model_order]
    colors = ["#0284C7", "#0F766E", "#6366F1"]

    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, r2_vals, width=w, label="Test R²", color="#0F766E")
    axes[0].bar(x + w / 2, cv_r2_vals, width=w, label="5-Fold CV R²", color="#94A3B8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=9.5)
    axes[0].set_ylim(max(0.0, min(r2_vals + cv_r2_vals) - 0.08), 1.02)
    axes[0].set_title("Koefisien Determinasi (R² ↑)", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for idx, val in enumerate(r2_vals):
        axes[0].text(idx - w / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    bars_rmse = axes[1].bar(names, rmse_m_vals, color=colors, width=0.52)
    axes[1].set_title("RMSE Test Set (Juta Rp ↓)", fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=9.5)
    for bar, val in zip(bars_rmse, rmse_m_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(rmse_m_vals) * 0.02, f"{val:.1f}", ha="center", fontsize=9, fontweight="bold")

    bars_mape = axes[2].bar(names, mape_vals, color=colors, width=0.52)
    axes[2].set_title("MAPE Test Set (% ↓)", fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=9.5)
    for bar, val in zip(bars_mape, mape_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(mape_vals) * 0.02, f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Perbandingan Performa 3 Algoritma Regresi — BumiPrice", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    comparison_path = artifacts_dir / "model_comparison.png"
    fig.savefig(comparison_path, bbox_inches="tight")
    plt.close(fig)

    # 4. Feature Importance / Koefisien Fitur (Top 15 pada model terbaik)
    top_coefs = best_data["coefficients"][:15][::-1]
    labels = [c["label"] for c in top_coefs]
    vals_m = [c["coefficient"] / 1e6 for c in top_coefs]
    bar_colors = ["#0F766E" if v >= 0 else "#DC2626" for v in vals_m]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=150)
    ax.barh(labels, vals_m, color=bar_colors, edgecolor="white", height=0.68)
    ax.axvline(0.0, color="#334155", linewidth=1.1)
    ax.set_title(
        f"Top 15 Koefisien Fitur Terstandarisasi ({best_data['display_name']})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Pengaruh Koefisien (Juta Rp per 1 Standar Deviasi / Kategori Aktif)")
    fig.tight_layout()
    feat_path = artifacts_dir / "feature_importance.png"
    fig.savefig(feat_path, bbox_inches="tight")
    plt.close(fig)

    # 5. EDA: Rata-rata Harga & Harga per m2 per Kecamatan
    kec_df = pd.DataFrame(eda_summary["by_kecamatan"]).sort_values("avg_price_rp", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)

    ax1.barh(kec_df["kecamatan"], kec_df["avg_price_rp"] / 1e9, color="#0F766E", height=0.65)
    ax1.set_title("Rata-Rata Harga Properti per Kecamatan", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Rata-Rata Harga (Miliar Rp)")

    kec_m2 = kec_df.sort_values("avg_price_per_m2_rp", ascending=True)
    ax2.barh(kec_m2["kecamatan"], kec_m2["avg_price_per_m2_rp"] / 1e6, color="#0284C7", height=0.65)
    ax2.set_title("Rata-Rata Harga per m² Tanah per Kecamatan", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Harga Tanah Efektif (Juta Rp / m²)")

    fig.suptitle("Analisis Harga Properti Bandung Berdasarkan Kecamatan", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    eda_path = artifacts_dir / "eda_price_by_kecamatan.png"
    fig.savefig(eda_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "actual_vs_predicted": "/artifacts/actual_vs_predicted.png",
        "residual_plot": "/artifacts/residual_plot.png",
        "model_comparison": "/artifacts/model_comparison.png",
        "feature_importance": "/artifacts/feature_importance.png",
        "eda_price_by_kecamatan": "/artifacts/eda_price_by_kecamatan.png",
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Menjalankan pipeline pelatihan lengkap dan menyimpan seluruh artefak."""
    df, audit = load_and_audit_data(data_path)
    eda_summary = build_eda_summary(df, audit)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].to_numpy(dtype=float)

    # Strict Featurization Ordering: Split 80:20 dilakukan SEBELUM fitting transformer apa pun
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=X["tipe_properti"],
    )

    # Naive Mean Baseline (DummyRegressor) sebagai pembanding titik nol akademis
    naive_model = DummyRegressor(strategy="mean")
    naive_model.fit(X_train, y_train)
    naive_test_pred = naive_model.predict(X_test)
    naive_metrics = compute_regression_metrics(y_test, naive_test_pred)

    # Definisi 3 model regresi wajib (Non Black-Box)
    candidate_specs = [
        {
            "key": "multiple_linear_regression",
            "display_name": "Multiple Linear Regression",
            "short_name": "Multiple Linear",
            "role": "Baseline Utama",
            "is_polynomial": False,
            "description": (
                "Regresi linear berganda (OLS) sebagai baseline interpretatif utama "
                "sesuai materi Pengenalan Pola."
            ),
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_linear_preprocessor()),
                    ("regressor", LinearRegression()),
                ]
            ),
        },
        {
            "key": "polynomial_regression",
            "display_name": "Polynomial Regression (Degree 2)",
            "short_name": "Polynomial (Deg 2)",
            "role": "Model Non-Linear Polinomial",
            "is_polynomial": True,
            "description": (
                "Ekspansi polinomial derajat 2 pada fitur numerik (kuadrat luas & interaksi "
                "antar dimensi) untuk menangkap efek non-linear harga properti."
            ),
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_poly_preprocessor()),
                    ("regressor", LinearRegression()),
                ]
            ),
        },
        {
            "key": "ridge_regression",
            "display_name": "Ridge Regression (L2)",
            "short_name": "Ridge (L2)",
            "role": "Model Linear Terregularisasi",
            "is_polynomial": False,
            "description": (
                "Regresi linear dengan penalti L2 (RidgeCV) untuk meredam multikolinearitas "
                "antar fitur luas bangunan, kamar, dan variabel dummy kecamatan."
            ),
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_linear_preprocessor()),
                    (
                        "regressor",
                        RidgeCV(
                            alphas=[0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0],
                            cv=5,
                        ),
                    ),
                ]
            ),
        },
    ]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models_payload: Dict[str, Any] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}

    for spec in candidate_specs:
        key = spec["key"]
        pipe: Pipeline = spec["pipeline"]

        # 5-Fold Cross-Validation murni pada training set
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
            n_jobs=None,
        )

        # Fit penuh pada X_train
        pipe.fit(X_train, y_train)
        fitted_pipelines[key] = pipe

        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)

        train_metrics = compute_regression_metrics(y_train, y_train_pred)
        test_metrics = compute_regression_metrics(y_test, y_test_pred)

        residuals = y_test - y_test_pred
        residual_stats = {
            "mean": round(float(np.mean(residuals)), 2),
            "std": round(float(np.std(residuals)), 2),
            "min": round(float(np.min(residuals)), 2),
            "max": round(float(np.max(residuals)), 2),
            "median": round(float(np.median(residuals)), 2),
        }

        test_predictions = []
        for idx, (_, row) in enumerate(X_test.iterrows()):
            actual_val = float(y_test[idx])
            pred_val = float(y_test_pred[idx])
            resid_val = actual_val - pred_val
            err_pct = abs(resid_val / actual_val) * 100.0 if actual_val != 0 else 0.0
            test_predictions.append(
                {
                    "actual_rp": round(actual_val, 0),
                    "predicted_rp": round(pred_val, 0),
                    "residual_rp": round(resid_val, 0),
                    "error_pct": round(err_pct, 2),
                    "kecamatan": str(row["kecamatan"]),
                    "tipe_properti": str(row["tipe_properti"]),
                    "sertifikat": str(row["sertifikat"]),
                    "luas_tanah_m2": float(row["luas_tanah_m2"]),
                    "luas_bangunan_m2": float(row["luas_bangunan_m2"]),
                }
            )

        intercept_val, coef_list = extract_coefficients(pipe, spec["is_polynomial"])
        hyperparams: Dict[str, Any] = {}
        reg_step = pipe.named_steps["regressor"]
        if hasattr(reg_step, "alpha_"):
            hyperparams["best_alpha"] = float(reg_step.alpha_)
        if spec["is_polynomial"]:
            hyperparams["polynomial_degree"] = 2
            hyperparams["num_transformed_features"] = len(coef_list)
        else:
            hyperparams["num_transformed_features"] = len(coef_list)

        models_payload[key] = {
            "key": key,
            "display_name": spec["display_name"],
            "short_name": spec["short_name"],
            "role": spec["role"],
            "is_polynomial": spec["is_polynomial"],
            "description": spec["description"],
            "hyperparams": hyperparams,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "overfitting_gap_r2": round(train_metrics["r2"] - test_metrics["r2"], 6),
            "cv_metrics": {
                "cv_r2_mean": round(float(np.mean(cv_scores["test_r2"])), 6),
                "cv_r2_std": round(float(np.std(cv_scores["test_r2"])), 6),
                "cv_rmse_mean": round(float(-np.mean(cv_scores["test_neg_rmse"])), 2),
                "cv_mae_mean": round(float(-np.mean(cv_scores["test_neg_mae"])), 2),
            },
            "residual_stats": residual_stats,
            "slice_metrics": compute_slice_metrics(X_test, y_test, y_test_pred),
            "intercept": intercept_val,
            "coefficients": coef_list,
            "test_predictions": test_predictions,
        }

    # Pilih model terbaik berdasarkan Test RMSE terendah (sekaligus R2 tertinggi)
    best_model_key = min(
        models_payload.keys(),
        key=lambda k: models_payload[k]["test_metrics"]["rmse"],
    )
    best_pipeline = fitted_pipelines[best_model_key]

    # Simpan artefak .joblib
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline.named_steps["preprocessor"], artifacts_dir / "preprocessor.joblib")
    joblib.dump(best_pipeline.named_steps["regressor"], artifacts_dir / "model.joblib")
    joblib.dump(fitted_pipelines, artifacts_dir / "all_models.joblib")

    # Buat grafik evaluasi PNG
    plot_urls = generate_evaluation_plots(models_payload, best_model_key, eda_summary, artifacts_dir)

    metrics_output = {
        "metadata": {
            "project": "BumiPrice",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_path": "data/bandung_property.csv",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "split_ratio": "80:20",
            "cv_folds": 5,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "target_column": TARGET_COL,
        },
        "best_model_key": best_model_key,
        "best_model_name": models_payload[best_model_key]["display_name"],
        "selection_criterion": "Lowest Test RMSE (Highest Test R²)",
        "naive_baseline": {
            "display_name": "Naive Mean Baseline (DummyRegressor)",
            "test_metrics": naive_metrics,
        },
        "models": models_payload,
        "artifact_plots": plot_urls,
        "eda_summary": eda_summary,
    }

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, ensure_ascii=False, indent=2, allow_nan=False)

    return metrics_output


def main() -> None:
    metrics_output = train_and_evaluate()
    best_key = metrics_output["best_model_key"]

    print("=" * 76)
    print("BumiPrice — Hasil Pelatihan & Validasi Model Regresi (Split 80:20 + 5-Fold CV)")
    print("=" * 76)
    print(
        f"Dataset: {metrics_output['metadata']['total_rows']} baris "
        f"(Train={metrics_output['metadata']['train_rows']}, Test={metrics_output['metadata']['test_rows']})"
    )
    print(
        f"Naive Mean Baseline -> Test R²: {metrics_output['naive_baseline']['test_metrics']['r2']:.4f} | "
        f"RMSE: Rp {metrics_output['naive_baseline']['test_metrics']['rmse']/1e6:.1f} Jt\n"
    )

    for key, m in metrics_output["models"].items():
        tm = m["test_metrics"]
        cv_m = m["cv_metrics"]
        star = " [TERBAIK]" if key == best_key else ""
        print(
            f"- {m['display_name']}{star}\n"
            f"  Test R²: {tm['r2']:.4f} | CV R²: {cv_m['cv_r2_mean']:.4f} (±{cv_m['cv_r2_std']:.4f}) | "
            f"Train R²: {m['train_metrics']['r2']:.4f}\n"
            f"  MAE: Rp {tm['mae']/1e6:.2f} Jt | RMSE: Rp {tm['rmse']/1e6:.2f} Jt | MAPE: {tm['mape']:.2f}%"
        )

    best_top_coefs = metrics_output["models"][best_key]["coefficients"][:5]
    print("\nTop 5 Koefisien Fitur pada Model Terbaik:")
    for item in best_top_coefs:
        print(f"  * {item['label']}: Rp {item['coefficient']:,.0f}")

    print(f"\nArtefak berhasil disimpan ke: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
