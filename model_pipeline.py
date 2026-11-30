"""Modul pipeline pembelajaran mesin BumiPrice (100% Python + Scikit-Learn).

Mengimplementasikan materi kuliah Pengenalan Pola berbasis Pembelajaran Mesin:
1. Pembagian dataset 80% Training dan 20% Testing (Unseen Data) sebelum preprocessing.
2. 4 Algoritma Regresi Wajib:
   - Regresi Linier Sederhana (1 fitur: luas_tanah -> y = b0 + b1*x)
   - Regresi Linier Berganda (Model Utama, seluruh fitur -> y = b0 + b1*x1 + ... + bn*xn)
   - Regresi Polinomial (degree=2)
   - Support Vector Regression (SVR, kernel RBF dengan StandardScaler)
3. Validasi K-Fold Cross-Validation (K=5) untuk mendeteksi overfitting.
4. 4 Metrik Evaluasi Wajib: MSE, RMSE, MAE, dan R-Squared (R²).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "bandung_property.csv"

CATEGORICAL_FEATURES = ["kecamatan"]
NUMERIC_FEATURES = ["luas_tanah", "luas_bangunan", "kamar_tidur", "kamar_mandi"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COL = "harga_juta"
REQUIRED_COLUMNS = ALL_FEATURES + [TARGET_COL]

MODEL_SIMPLE = "Regresi Linier Sederhana"
MODEL_MULTIPLE = "Regresi Linier Berganda"
MODEL_POLY = "Regresi Polinomial (Degree 2)"
MODEL_SVR = "Support Vector Regression (SVR)"

MODEL_ORDER = [MODEL_SIMPLE, MODEL_MULTIPLE, MODEL_POLY, MODEL_SVR]
PRIMARY_MODEL_NAME = MODEL_MULTIPLE


@dataclass
class PipelineBundle:
    """Menyimpan seluruh artefak hasil training, evaluasi, dan validasi 4 model."""

    df_clean: pd.DataFrame
    audit: Dict[str, Any]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    models: Dict[str, Any]
    results: Dict[str, Dict[str, Any]]
    comparison_df: pd.DataFrame
    kecamatan_list: List[str]
    simple_equation: Dict[str, Any]
    multiple_equation: Dict[str, Any]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung tepat 4 metrik evaluasi wajib: MSE, RMSE, MAE, dan R²."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
    }


def load_and_clean_dataset(source: Path | pd.DataFrame = DEFAULT_DATASET_PATH) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Memuat dan membersihkan dataset CSV properti Bandung dengan audit transparan."""
    if isinstance(source, pd.DataFrame):
        raw_df = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan di '{path}'. Jalankan 'python generate_data.py' terlebih dahulu."
            )
        raw_df = pd.read_csv(path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom wajib tidak lengkap pada dataset: {', '.join(missing_cols)}. "
            f"Kolom wajib: {', '.join(REQUIRED_COLUMNS)}"
        )

    df = raw_df[REQUIRED_COLUMNS].copy()
    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    duplicate_rows = int(df.duplicated().sum())

    # Bersihkan string kecamatan dan paksa kolom numerik ke angka
    df["kecamatan"] = df["kecamatan"].astype(str).str.strip()
    df.loc[df["kecamatan"].isin(["", "nan", "None"]), "kecamatan"] = np.nan

    for col in NUMERIC_FEATURES + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Hapus baris tanpa target valid atau luas_tanah tidak valid
    invalid_mask = (
        df[TARGET_COL].isna()
        | (df[TARGET_COL] <= 0)
        | df["luas_tanah"].isna()
        | (df["luas_tanah"] <= 0)
        | df["kecamatan"].isna()
        | (df["luas_bangunan"] < 0)
        | (df["kamar_tidur"] < 0)
        | (df["kamar_mandi"] < 0)
    )
    dropped_rows = int(invalid_mask.sum())
    clean_df = df.loc[~invalid_mask].reset_index(drop=True)

    if len(clean_df) < 25:
        raise ValueError("Jumlah data bersih terlalu sedikit untuk split 80:20 dan 5-Fold CV.")

    # Konsistensi tanah kosong: jika luas_bangunan == 0, kamar tidur & mandi = 0
    tanah_mask = clean_df["luas_bangunan"].fillna(0) == 0
    clean_df.loc[tanah_mask, ["kamar_tidur", "kamar_mandi"]] = 0

    audit = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "dropped_invalid_rows": dropped_rows,
        "duplicate_rows": duplicate_rows,
        "total_missing_before": int(sum(missing_before.values())),
        "missing_per_column": missing_before,
        "tanah_kosong_rows": int(tanah_mask.sum()),
        "rumah_rows": int((~tanah_mask).sum()),
    }
    return clean_df, audit


def _build_models() -> Dict[str, Any]:
    """Membangun tepat 4 pipeline model regresi sesuai silabus Pengenalan Pola."""
    # 1. Regresi Linier Sederhana (1 fitur: luas_tanah)
    simple_preprocessor = ColumnTransformer(
        transformers=[
            (
                "luas_tanah",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                ["luas_tanah"],
            )
        ],
        remainder="drop",
    )
    simple_model = Pipeline(
        steps=[
            ("preprocessor", simple_preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    # 2. Regresi Linier Berganda (Model Utama — seluruh fitur, tanpa scaling agar koefisien langsung dalam Juta Rp/unit)
    multiple_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=True,
    )
    multiple_model = Pipeline(
        steps=[
            ("preprocessor", multiple_preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    # 3. Regresi Polinomial (Degree 2 pada fitur numerik + One-Hot kecamatan + OLS)
    poly_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=True,
    )
    poly_model = Pipeline(
        steps=[
            ("preprocessor", poly_preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    # 4. Support Vector Regression (SVR, kernel RBF dengan StandardScaler pada fitur & target)
    svr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=True,
    )
    svr_pipeline = Pipeline(
        steps=[
            ("preprocessor", svr_preprocessor),
            ("regressor", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
        ]
    )
    svr_model = TransformedTargetRegressor(
        regressor=svr_pipeline,
        transformer=StandardScaler(),
    )

    return {
        MODEL_SIMPLE: simple_model,
        MODEL_MULTIPLE: multiple_model,
        MODEL_POLY: poly_model,
        MODEL_SVR: svr_model,
    }


def diagnose_fit_status(train_r2: float, cv_r2: float, test_r2: float) -> str:
    """Mendiagnosis kondisi overfitting / underfitting dari perbandingan Train, CV, dan Test R²."""
    gap_cv = train_r2 - cv_r2
    gap_test = train_r2 - test_r2

    if cv_r2 < 0.65 and train_r2 < 0.70:
        return "Underfitting (Kapasitas Fitur Terbatas)"
    if gap_cv > 0.10 or gap_test > 0.10:
        return "Overfitting (Selisih Train vs Validasi Tinggi)"
    if gap_cv > 0.04 or gap_test > 0.04:
        return "Indikasi Overfitting Ringan"
    return "Good Fit (Generalisasi Stabil)"


def _format_feature_label(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        name = raw_name[len("num__") :]
        mapping = {
            "luas_tanah": "Luas Tanah (m²)",
            "luas_bangunan": "Luas Bangunan (m²)",
            "kamar_tidur": "Kamar Tidur",
            "kamar_mandi": "Kamar Mandi",
        }
        return mapping.get(name, name)
    if raw_name.startswith("cat__kecamatan_"):
        return f"Kecamatan: {raw_name[len('cat__kecamatan_'):]}"
    return raw_name


def train_and_evaluate_all(
    source: Path | pd.DataFrame = DEFAULT_DATASET_PATH,
    test_size: float = 0.20,
    n_splits: int = 5,
    random_state: int = 42,
) -> PipelineBundle:
    """Menjalankan alur lengkap: load -> split 80:20 -> 5-Fold CV -> fit -> evaluasi 4 metrik."""
    df_clean, audit = load_and_clean_dataset(source)
    X = df_clean[ALL_FEATURES].copy()
    y = df_clean[TARGET_COL].to_numpy(dtype=float)

    # Split 80% Training / 20% Testing SEBELUM fitting preprocessor apa pun (mencegah data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    models = _build_models()
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for name in MODEL_ORDER:
        estimator = models[name]

        # 5-Fold Cross-Validation murni pada Data Training (80%)
        cv_out = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=kfold,
            scoring={
                "mse": "neg_mean_squared_error",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            return_train_score=False,
        )

        cv_metrics = {
            "MSE": round(float(-np.mean(cv_out["test_mse"])), 2),
            "RMSE": round(float(-np.mean(cv_out["test_rmse"])), 2),
            "MAE": round(float(-np.mean(cv_out["test_mae"])), 2),
            "R2": round(float(np.mean(cv_out["test_r2"])), 4),
            "R2_std": round(float(np.std(cv_out["test_r2"])), 4),
            "fold_r2": [round(float(v), 4) for v in cv_out["test_r2"]],
            "fold_rmse": [round(float(-v), 2) for v in cv_out["test_rmse"]],
        }

        # Latih penuh pada Data Training (80%) lalu evaluasi pada Training dan Testing (20% unseen)
        estimator.fit(X_train, y_train)
        y_train_pred = np.asarray(estimator.predict(X_train), dtype=float)
        y_test_pred = np.asarray(estimator.predict(X_test), dtype=float)

        train_metrics = compute_metrics(y_train, y_train_pred)
        test_metrics = compute_metrics(y_test, y_test_pred)
        fit_status = diagnose_fit_status(train_metrics["R2"], cv_metrics["R2"], test_metrics["R2"])

        results[name] = {
            "name": name,
            "is_primary": name == PRIMARY_MODEL_NAME,
            "train_metrics": train_metrics,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "gap_train_cv_r2": round(train_metrics["R2"] - cv_metrics["R2"], 4),
            "gap_train_test_r2": round(train_metrics["R2"] - test_metrics["R2"], 4),
            "fit_status": fit_status,
            "y_train_pred": y_train_pred,
            "y_test_pred": y_test_pred,
            "residuals_test": y_test - y_test_pred,
        }

        comparison_rows.append(
            {
                "Model Regresi": name,
                "Peran": "Model Utama" if name == PRIMARY_MODEL_NAME else "Pembanding",
                "Train R²": train_metrics["R2"],
                "CV R² (5-Fold)": cv_metrics["R2"],
                "Test R²": test_metrics["R2"],
                "Test MSE": test_metrics["MSE"],
                "Test RMSE (Juta Rp)": test_metrics["RMSE"],
                "Test MAE (Juta Rp)": test_metrics["MAE"],
                "Status Generalisasi": fit_status,
            }
        )

    # Ekstrak persamaan eksplisit Regresi Linier Sederhana: y = b0 + b1 * luas_tanah
    simple_reg: LinearRegression = models[MODEL_SIMPLE].named_steps["regressor"]
    b0_simple = float(simple_reg.intercept_)
    b1_simple = float(simple_reg.coef_[0])
    simple_equation = {
        "b0": round(b0_simple, 4),
        "b1": round(b1_simple, 4),
        "formula_latex": (
            rf"\hat{{y}} = {b0_simple:.2f} + ({b1_simple:.2f}) \times \text{{luas\_tanah}}"
            if b1_simple < 0
            else rf"\hat{{y}} = {b0_simple:.2f} + {b1_simple:.2f} \times \text{{luas\_tanah}}"
        ),
    }

    # Ekstrak persamaan & tabel koefisien Regresi Linier Berganda (Model Utama)
    mult_pipe: Pipeline = models[MODEL_MULTIPLE]
    mult_pre: ColumnTransformer = mult_pipe.named_steps["preprocessor"]
    mult_reg: LinearRegression = mult_pipe.named_steps["regressor"]
    mult_features = list(mult_pre.get_feature_names_out())
    mult_coefs = [float(c) for c in mult_reg.coef_]
    b0_mult = float(mult_reg.intercept_)

    encoder: OneHotEncoder = mult_pre.named_transformers_["cat"].named_steps["encoder"]
    ref_kecamatan = str(encoder.categories_[0][0])

    coef_rows = []
    for raw_feat, coef_val in zip(mult_features, mult_coefs):
        coef_rows.append(
            {
                "Fitur": _format_feature_label(raw_feat),
                "Raw Feature": raw_feat,
                "Koefisien (b_i, Juta Rp)": round(coef_val, 4),
                "Arah Pengaruh": "Menaikkan Harga (+)" if coef_val >= 0 else "Menurunkan Harga (-)",
            }
        )
    coef_df = pd.DataFrame(coef_rows)

    multiple_equation = {
        "b0": round(b0_mult, 4),
        "reference_kecamatan": ref_kecamatan,
        "coef_df": coef_df,
    }

    comparison_df = pd.DataFrame(comparison_rows)
    kecamatan_list = sorted(df_clean["kecamatan"].unique().tolist())

    return PipelineBundle(
        df_clean=df_clean,
        audit=audit,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        models=models,
        results=results,
        comparison_df=comparison_df,
        kecamatan_list=kecamatan_list,
        simple_equation=simple_equation,
        multiple_equation=multiple_equation,
    )


def predict_property(
    bundle: PipelineBundle,
    kecamatan: str,
    luas_tanah: float,
    luas_bangunan: float,
    kamar_tidur: int,
    kamar_mandi: int,
) -> Dict[str, Any]:
    """Memprediksi harga properti (Juta Rupiah) pada ke-4 model regresi."""
    if luas_tanah <= 0:
        raise ValueError("Luas tanah harus lebih besar dari 0 m².")
    if luas_bangunan < 0 or kamar_tidur < 0 or kamar_mandi < 0:
        raise ValueError("Luas bangunan, kamar tidur, dan kamar mandi tidak boleh bernilai negatif.")

    # Jika tanah kosong (luas_bangunan == 0), pastikan kamar = 0
    if luas_bangunan == 0:
        kamar_tidur = 0
        kamar_mandi = 0

    input_df = pd.DataFrame(
        [
            {
                "kecamatan": kecamatan.strip(),
                "luas_tanah": float(luas_tanah),
                "luas_bangunan": float(luas_bangunan),
                "kamar_tidur": int(kamar_tidur),
                "kamar_mandi": int(kamar_mandi),
            }
        ],
        columns=ALL_FEATURES,
    )

    predictions: Dict[str, float] = {}
    for name in MODEL_ORDER:
        raw_pred = float(bundle.models[name].predict(input_df)[0])
        predictions[name] = round(max(50.0, raw_pred), 2)

    # Hitung breakdown kontribusi eksplisit untuk Regresi Linier Berganda (Model Utama)
    mult_pipe: Pipeline = bundle.models[MODEL_MULTIPLE]
    mult_pre: ColumnTransformer = mult_pipe.named_steps["preprocessor"]
    mult_reg: LinearRegression = mult_pipe.named_steps["regressor"]
    x_vec = np.asarray(mult_pre.transform(input_df)[0], dtype=float)
    feat_names = list(mult_pre.get_feature_names_out())
    coefs = np.asarray(mult_reg.coef_, dtype=float)

    breakdown_rows = [
        {
            "Komponen": f"Intercept (b₀, referensi: {bundle.multiple_equation['reference_kecamatan']})",
            "Nilai Input (x_i)": 1.0,
            "Koefisien (b_i)": round(float(mult_reg.intercept_), 4),
            "Kontribusi (Juta Rp)": round(float(mult_reg.intercept_), 2),
        }
    ]
    for raw_feat, x_val, b_val in zip(feat_names, x_vec, coefs):
        if abs(x_val) > 1e-9 or raw_feat.startswith("num__"):
            breakdown_rows.append(
                {
                    "Komponen": _format_feature_label(raw_feat),
                    "Nilai Input (x_i)": round(float(x_val), 2),
                    "Koefisien (b_i)": round(float(b_val), 4),
                    "Kontribusi (Juta Rp)": round(float(x_val * b_val), 2),
                }
            )

    return {
        "input": input_df.iloc[0].to_dict(),
        "primary_model": PRIMARY_MODEL_NAME,
        "primary_prediction_juta": predictions[PRIMARY_MODEL_NAME],
        "all_predictions_juta": predictions,
        "multiple_breakdown_df": pd.DataFrame(breakdown_rows),
    }


if __name__ == "__main__":
    bundle = train_and_evaluate_all()
    print("=" * 84)
    print("BumiPrice — Evaluasi 4 Algoritma Regresi (Split 80:20 + 5-Fold Cross-Validation)")
    print("=" * 84)
    print(
        f"Dataset bersih: {bundle.audit['clean_rows']} baris "
        f"(Training={len(bundle.X_train)}, Testing={len(bundle.X_test)})"
    )
    print(f"Persamaan Regresi Linier Sederhana: y = {bundle.simple_equation['b0']} + {bundle.simple_equation['b1']} * luas_tanah\n")
    print(bundle.comparison_df.to_string(index=False))
