"""Pipeline Machine Learning / AI (Regresi) untuk Pengenalan Pola & Proyeksi Harga Tanah Jangka Panjang.

Sesuai topik Tugas Besar Kecerdasan Buatan: Pengenalan Pola berbasis Pembelajaran Mesin (Regresi).
Menggunakan 4 variasi teknik Regresi murni agar mudah dijelaskan, divalidasi, dan dievaluasi:
1. Log-Linear Makro (Model Utama) : Regresi Eksponensial pada ln(harga_riil) + efek makro + inflasi majemuk
2. Regresi Linier Sederhana       : 1 fitur waktu (tahun_relatif) sebagai baseline garis lurus
3. Regresi Linier Berganda (OLS)  : Seluruh fitur (waktu + kecamatan + inflasi & makroekonomi)
4. Regresi Polinomial (Degree 2)  : Fitur kuadratik & interaksi untuk menangkap kurva non-linier
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXCEL_PATH = PROJECT_ROOT / "Datafix" / "Tabel_Bab_Data_BumiPrice_Bandung.xlsx"
if not DEFAULT_EXCEL_PATH.exists():
    _lower_excel = PROJECT_ROOT / "datafix" / "Tabel_Bab_Data_BumiPrice_Bandung.xlsx"
    if _lower_excel.exists():
        DEFAULT_EXCEL_PATH = _lower_excel
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "bandung_land_historical.csv"
DEFAULT_DATASET_PATH = DEFAULT_EXCEL_PATH
MIN_TUBES_SAMPLES = 100

CORE_REQUIRED_COLUMNS = ["tahun", "kecamatan", "harga_per_m2_juta"]
MACRO_FEATURE_DEFAULTS: Dict[str, float] = {
    "inflasi_persen": 2.92,
    "bi_rate_persen": 4.75,
    "pertumbuhan_pdrb_persen": 5.29,
    "pertumbuhan_penduduk_persen": 1.04,
    "indeks_infrastruktur": 8.50,
}
MACRO_COLUMNS = list(MACRO_FEATURE_DEFAULTS.keys())
NON_INFLATION_MACRO_COLUMNS = [
    "bi_rate_persen",
    "pertumbuhan_pdrb_persen",
    "pertumbuhan_penduduk_persen",
    "indeks_infrastruktur",
]

MODEL_LOG_LINEAR = "Regresi Log-Linear Makro (Utama)"
MODEL_SIMPLE_LINEAR = "Regresi Linier Sederhana"
MODEL_MULTIPLE_LINEAR = "Regresi Linier Berganda (OLS)"
MODEL_POLY = "Regresi Polinomial (Deg 2)"

MODEL_ORDER = [
    MODEL_LOG_LINEAR,
    MODEL_SIMPLE_LINEAR,
    MODEL_MULTIPLE_LINEAR,
    MODEL_POLY,
]
PRIMARY_MODEL_NAME = MODEL_LOG_LINEAR


class LogLinearMacroRegressor(BaseEstimator, RegressorMixin):
    """Regresi Log-Linear dua-tahap untuk pola pertumbuhan majemuk harga tanah riil + faktor makro.

    Tahap 1: Mempelajari tren eksponensial (log-linear) per kecamatan terhadap waktu.
    Tahap 2: Mempelajari pengaruh deviasi faktor makroekonomi (BI-Rate, PDRB, penduduk,
             dan infrastruktur) terhadap residual log-harga riil dengan regresi terregularisasi.
    """

    def __init__(self, alpha_trend: float = 1.0, alpha_macro: float = 5.0) -> None:
        self.alpha_trend = alpha_trend
        self.alpha_macro = alpha_macro

    def fit(self, df_X: pd.DataFrame, y_log_real: np.ndarray) -> "LogLinearMacroRegressor":
        self.kecamatan_list_ = sorted(df_X["kecamatan"].astype(str).unique().tolist())
        X_trend = self._build_trend_matrix(df_X)
        self.trend_scaler_ = StandardScaler()
        X_trend_scaled = self.trend_scaler_.fit_transform(X_trend)

        self.trend_model_ = Ridge(alpha=self.alpha_trend)
        self.trend_model_.fit(X_trend_scaled, y_log_real)

        trend_pred = self.trend_model_.predict(X_trend_scaled)
        residuals = y_log_real - trend_pred

        self.kec_macro_baseline_: Dict[str, np.ndarray] = {}
        global_macro_mean = df_X[NON_INFLATION_MACRO_COLUMNS].mean().to_numpy(dtype=float)
        self.global_macro_mean_ = global_macro_mean
        for kec in self.kecamatan_list_:
            sub = df_X[df_X["kecamatan"] == kec]
            self.kec_macro_baseline_[kec] = sub[NON_INFLATION_MACRO_COLUMNS].mean().to_numpy(dtype=float)

        X_macro_dev = self._build_macro_deviation_matrix(df_X)
        self.macro_scaler_ = StandardScaler()
        X_macro_scaled = self.macro_scaler_.fit_transform(X_macro_dev)

        self.macro_model_ = Ridge(alpha=self.alpha_macro)
        self.macro_model_.fit(X_macro_scaled, residuals)
        return self

    def predict(self, df_X: pd.DataFrame) -> np.ndarray:
        X_trend = self._build_trend_matrix(df_X)
        trend_pred = self.trend_model_.predict(self.trend_scaler_.transform(X_trend))

        X_macro_dev = self._build_macro_deviation_matrix(df_X)
        macro_adj = self.macro_model_.predict(self.macro_scaler_.transform(X_macro_dev))
        return np.clip(trend_pred + macro_adj, -10.0, 25.0)

    def _build_trend_matrix(self, df_X: pd.DataFrame) -> np.ndarray:
        t = df_X["tahun_relatif"].to_numpy(dtype=float).reshape(-1, 1)
        cols = [t]
        kec_series = df_X["kecamatan"].astype(str).to_numpy()
        for kec in self.kecamatan_list_:
            is_kec = (kec_series == kec).astype(float).reshape(-1, 1)
            cols.append(is_kec)
            cols.append(is_kec * t)
        return np.hstack(cols)

    def _build_macro_deviation_matrix(self, df_X: pd.DataFrame) -> np.ndarray:
        raw = df_X[NON_INFLATION_MACRO_COLUMNS].to_numpy(dtype=float)
        kec_series = df_X["kecamatan"].astype(str).to_numpy()
        baselines = np.array(
            [self.kec_macro_baseline_.get(k, self.global_macro_mean_) for k in kec_series],
            dtype=float,
        )
        return raw - baselines

    def get_kecamatan_real_cagr(self) -> Dict[str, float]:
        scales = np.where(self.trend_scaler_.scale_ == 0, 1.0, self.trend_scaler_.scale_)
        raw_coefs = self.trend_model_.coef_ / scales
        base_slope = float(raw_coefs[0])
        cagr_map: Dict[str, float] = {}
        for idx, kec in enumerate(self.kecamatan_list_):
            kec_slope_offset = float(raw_coefs[1 + idx * 2 + 1])
            total_slope = base_slope + kec_slope_offset
            cagr_map[kec] = round(float((np.exp(total_slope) - 1.0) * 100.0), 3)
        return cagr_map

    def get_macro_effects_df(self) -> pd.DataFrame:
        scales = np.where(self.macro_scaler_.scale_ == 0, 1.0, self.macro_scaler_.scale_)
        raw_coefs = self.macro_model_.coef_ / scales
        rows = []
        for fname, c_std, c_raw in zip(
            NON_INFLATION_MACRO_COLUMNS, self.macro_model_.coef_, raw_coefs
        ):
            rows.append(
                {
                    "Faktor": fname,
                    "Efek Log-Riil per +1 Satuan": round(float(c_raw), 5),
                    "Efek Harga per +1 Satuan (%)": round(float((np.exp(c_raw) - 1.0) * 100.0), 3),
                    "Bobot Terstandarisasi": round(float(c_std), 4),
                }
            )
        return pd.DataFrame(rows)


@dataclass
class LandForecastBundle:
    """Menyimpan dataset bersih, hasil training, evaluasi metrik, dan artefak model Regresi."""

    df_clean: pd.DataFrame
    audit: Dict[str, Any]
    base_year: int
    last_year: int
    year_inflation_index: Dict[int, float]
    kecamatan_list: List[str]
    macro_defaults: Dict[str, float]
    macro_latest: Dict[str, float]
    macro_historical_mean: Dict[str, float]
    kecamatan_macro_defaults: Dict[str, Dict[str, float]]
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    models: Dict[str, Any]
    results: Dict[str, Dict[str, Any]]
    comparison_df: pd.DataFrame
    factor_coefficients_df: pd.DataFrame
    kecamatan_real_cagr: Dict[str, float]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung 4 metrik evaluasi regresi standar: MSE, RMSE, MAE, dan R²."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
    }


def _classify_generalization(train_r2: float, cv_r2: float, test_r2: float) -> str:
    """Mendiagnosis status generalisasi model (Underfitting / Good Fit / Overfitting)."""
    if train_r2 < 0.65 and test_r2 < 0.65:
        return "Underfitting"
    gap_cv = train_r2 - cv_r2
    gap_test = train_r2 - test_r2
    if gap_cv > 0.12 or gap_test > 0.15:
        return "Indikasi Overfitting"
    if test_r2 >= 0.85 and gap_cv <= 0.05:
        return "Good Fit (Stabil)"
    return "Cukup Baik (Tren Linier/Kurva Terbatas)"


def _build_cumulative_inflation_index(df: pd.DataFrame) -> Tuple[int, Dict[int, float]]:
    """Menghitung indeks inflasi kumulatif dari tahun awal dataset (base_year = 1.0)."""
    yearly_inf = df.groupby("tahun")["inflasi_persen"].mean().sort_index()
    years = list(yearly_inf.index.astype(int))
    base_year = years[0]
    index_map: Dict[int, float] = {base_year: 1.0}
    prev_year = base_year
    cum_val = 1.0

    for year in years[1:]:
        gap = max(1, year - prev_year)
        rate = float(yearly_inf.loc[year]) / 100.0
        rate = max(-0.5, min(rate, 2.0))
        cum_val *= (1.0 + rate) ** gap
        index_map[year] = cum_val
        prev_year = year

    return base_year, index_map


def _read_excel_smart(source: Any) -> pd.DataFrame:
    """Membaca sheet dataset dari file Excel (.xlsx/.xls) dengan deteksi otomatis baris header."""
    with pd.ExcelFile(source) as xl:
        preferred = [s for s in ("Dataset_160_Baris", "Dataset_170_Baris") if s in xl.sheet_names]
        candidates = preferred + [s for s in xl.sheet_names if s not in preferred]

        required_set = set(CORE_REQUIRED_COLUMNS)
        for sheet in candidates:
            preview = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=10)
            for row_idx in range(len(preview)):
                row_vals = {
                    str(v).strip()
                    for v in preview.iloc[row_idx].tolist()
                    if pd.notna(v)
                }
                if required_set.issubset(row_vals):
                    df = pd.read_excel(xl, sheet_name=sheet, header=row_idx)
                    df.columns = [str(c).strip() for c in df.columns]
                    return df

        df = pd.read_excel(xl, sheet_name=candidates[0])
        df.columns = [str(c).strip() for c in df.columns]
        return df


def _read_dataset_source(source: Path | str | pd.DataFrame | Any) -> pd.DataFrame:
    """Memuat DataFrame dari DataFrame, file Excel (.xlsx/.xls), atau file CSV."""
    if isinstance(source, pd.DataFrame):
        return source.copy()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan di '{path}'. Pastikan file Excel/CSV tersedia."
            )
        if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
            return _read_excel_smart(path)
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")

    # File-like object (mis. UploadedFile dari Streamlit)
    name = str(getattr(source, "name", "")).lower()
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        return _read_excel_smart(source)
    return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")


def load_and_clean_dataset(
    source: Path | str | pd.DataFrame | Any = DEFAULT_DATASET_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any], int, Dict[int, float]]:
    """Memuat, memvalidasi, dan membersihkan dataset historis harga tanah."""
    raw_df = _read_dataset_source(source)

    missing_core = [c for c in CORE_REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_core:
        raise ValueError(
            f"Kolom wajib tidak lengkap: {', '.join(missing_core)}. "
            f"Minimal harus ada kolom: {', '.join(CORE_REQUIRED_COLUMNS)}"
        )

    df = raw_df.copy()
    df["kecamatan"] = df["kecamatan"].astype(str).str.strip()
    df.loc[df["kecamatan"].isin(["", "nan", "None", "NaN"]), "kecamatan"] = np.nan

    df["tahun"] = pd.to_numeric(df["tahun"], errors="coerce")
    df["harga_per_m2_juta"] = pd.to_numeric(df["harga_per_m2_juta"], errors="coerce")

    added_default_cols: List[str] = []
    for col, default_val in MACRO_FEATURE_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default_val
            added_default_cols.append(col)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid_mask = (
        df["tahun"].isna()
        | (df["tahun"] < 1900)
        | (df["tahun"] > 2200)
        | df["kecamatan"].isna()
        | df["harga_per_m2_juta"].isna()
        | (df["harga_per_m2_juta"] <= 0)
    )
    dropped_rows = int(invalid_mask.sum())
    clean_df = df.loc[~invalid_mask].copy()
    clean_df["tahun"] = clean_df["tahun"].astype(int)

    if len(clean_df) < 12:
        raise ValueError(
            "Dataset bersih terlalu sedikit (< 12 baris). Tambahkan minimal beberapa tahun observasi."
        )

    for col, default_val in MACRO_FEATURE_DEFAULTS.items():
        median_val = clean_df[col].median()
        fill_val = float(median_val) if pd.notna(median_val) else default_val
        clean_df[col] = clean_df[col].fillna(fill_val)

    clean_df = clean_df.sort_values(["tahun", "kecamatan"]).reset_index(drop=True)
    base_year, year_inf_index = _build_cumulative_inflation_index(clean_df)

    clean_df["tahun_relatif"] = clean_df["tahun"] - base_year
    clean_df["indeks_inflasi_kumulatif"] = clean_df["tahun"].map(year_inf_index)
    clean_df["harga_riil_juta"] = clean_df["harga_per_m2_juta"] / clean_df["indeks_inflasi_kumulatif"]
    clean_df["log_harga_riil"] = np.log(clean_df["harga_riil_juta"])

    audit = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "dropped_invalid_rows": dropped_rows,
        "meets_min_100_samples": int(len(clean_df)) >= MIN_TUBES_SAMPLES,
        "unique_years": int(clean_df["tahun"].nunique()),
        "year_min": int(clean_df["tahun"].min()),
        "year_max": int(clean_df["tahun"].max()),
        "kecamatan_count": int(clean_df["kecamatan"].nunique()),
        "added_default_macro_cols": added_default_cols,
    }
    return clean_df, audit, base_year, year_inf_index


def _split_train_test_chronological(clean_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Membagi dataset secara kronologis (~80% tahun awal Train, ~20% tahun akhir Unseen Test)."""
    unique_years = sorted(clean_df["tahun"].unique().tolist())
    if len(unique_years) >= 5:
        n_test_years = max(1, int(round(len(unique_years) * 0.2)))
        split_year = unique_years[-n_test_years]
        train_df = clean_df[clean_df["tahun"] < split_year].copy()
        test_df = clean_df[clean_df["tahun"] >= split_year].copy()
        if len(train_df) >= 8 and len(test_df) >= 2:
            return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    split_idx = max(8, int(round(len(clean_df) * 0.8)))
    split_idx = min(split_idx, len(clean_df) - 2)
    return (
        clean_df.iloc[:split_idx].reset_index(drop=True),
        clean_df.iloc[split_idx:].reset_index(drop=True),
    )


def _build_standard_preprocessor(numeric_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["kecamatan"],
            ),
        ],
        remainder="drop",
    )


def _predict_nominal_from_model(
    model_name: str,
    model_obj: Any,
    df_features: pd.DataFrame,
    inflation_indices: np.ndarray,
) -> np.ndarray:
    """Memprediksi harga tanah nominal (Juta Rp / m²) dari model regresi."""
    if model_name == MODEL_LOG_LINEAR:
        log_real_pred = model_obj.predict(df_features)
        real_pred = np.exp(log_real_pred)
        return real_pred * inflation_indices

    if model_name == MODEL_SIMPLE_LINEAR:
        pred_nominal = model_obj.predict(df_features[["tahun_relatif"]])
        return np.maximum(0.05, pred_nominal)

    feature_cols = ["kecamatan", "tahun_relatif"] + MACRO_COLUMNS
    pred_nominal = model_obj.predict(df_features[feature_cols])
    return np.maximum(0.05, pred_nominal)


def _compute_log_linear_cv(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Menjalankan K-Fold Cross-Validation pada model utama dalam domain nominal."""
    n_splits = min(5, max(2, len(train_df) // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_r2: List[float] = []
    fold_rmse: List[float] = []

    y_log_all = train_df["log_harga_riil"].to_numpy()
    y_nom_all = train_df["harga_per_m2_juta"].to_numpy()
    inf_all = train_df["indeks_inflasi_kumulatif"].to_numpy()

    for tr_idx, val_idx in kf.split(train_df):
        est = LogLinearMacroRegressor(alpha_trend=1.0, alpha_macro=5.0)
        est.fit(train_df.iloc[tr_idx], y_log_all[tr_idx])
        pred_nom = np.exp(est.predict(train_df.iloc[val_idx])) * inf_all[val_idx]
        fold_r2.append(float(r2_score(y_nom_all[val_idx], pred_nom)))
        fold_rmse.append(float(np.sqrt(mean_squared_error(y_nom_all[val_idx], pred_nom))))

    return {
        "n_splits": n_splits,
        "cv_r2_mean": round(float(np.mean(fold_r2)), 4),
        "cv_r2_std": round(float(np.std(fold_r2)), 4),
        "cv_rmse_mean": round(float(np.mean(fold_rmse)), 4),
        "fold_r2": [round(v, 4) for v in fold_r2],
    }


def train_and_evaluate_models(
    source: Path | str | pd.DataFrame = DEFAULT_DATASET_PATH,
) -> LandForecastBundle:
    """Melatih, memvalidasi, dan mengevaluasi 4 model Regresi proyeksi harga tanah."""
    clean_df, audit, base_year, year_inf_index = load_and_clean_dataset(source)
    train_df, test_df = _split_train_test_chronological(clean_df)
    kecamatan_list = sorted(clean_df["kecamatan"].unique().tolist())

    latest_year = int(clean_df["tahun"].max())
    latest_slice = clean_df[clean_df["tahun"] == latest_year]
    span_years = max(1, latest_year - base_year)
    hist_inflasi_geom = ((year_inf_index[latest_year] ** (1.0 / span_years)) - 1.0) * 100.0

    macro_latest = {
        col: round(float(latest_slice[col].mean()), 2) for col in MACRO_COLUMNS
    }
    macro_historical_mean = {
        col: round(float(clean_df[col].mean()), 2) for col in MACRO_COLUMNS
    }
    macro_historical_mean["inflasi_persen"] = round(float(hist_inflasi_geom), 2)

    # Parameter terkalibrasi otomatis dari dataset:
    # - Inflasi memakai rata-rata majemuk historis penuh (2010-2025) untuk proyeksi jangka panjang
    # - Variabel makro lain memakai nilai aktual tahun terakhir (2025)
    macro_defaults = dict(macro_latest)
    macro_defaults["inflasi_persen"] = macro_historical_mean["inflasi_persen"]

    kecamatan_macro_defaults: Dict[str, Dict[str, float]] = {}
    for kec in kecamatan_list:
        kec_rows = clean_df[clean_df["kecamatan"] == kec].sort_values("tahun")
        kec_latest = kec_rows.iloc[-1]
        kec_dict = dict(macro_defaults)
        kec_dict["indeks_infrastruktur"] = round(float(kec_latest["indeks_infrastruktur"]), 2)
        kecamatan_macro_defaults[kec] = kec_dict

    y_train_nom = train_df["harga_per_m2_juta"].to_numpy()
    y_test_nom = test_df["harga_per_m2_juta"].to_numpy()

    # 1. Model Utama: Regresi Log-Linear Makro (2-Stage Tren Eksponensial + Efek Makro)
    log_linear_model = LogLinearMacroRegressor(alpha_trend=1.0, alpha_macro=5.0)
    log_linear_model.fit(train_df, train_df["log_harga_riil"].to_numpy())

    # 2. Regresi Linier Sederhana (1 fitur waktu: tahun_relatif)
    simple_linear_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", LinearRegression()),
        ]
    )
    simple_linear_model.fit(train_df[["tahun_relatif"]], y_train_nom)

    # 3. Regresi Linier Berganda (OLS: waktu + kecamatan + makroekonomi)
    std_num_cols = ["tahun_relatif"] + MACRO_COLUMNS
    multiple_linear_model = Pipeline(
        steps=[
            ("prep", _build_standard_preprocessor(std_num_cols)),
            ("reg", LinearRegression()),
        ]
    )
    multiple_linear_model.fit(train_df[["kecamatan"] + std_num_cols], y_train_nom)

    # 4. Regresi Polinomial (Degree 2)
    poly_prep = ColumnTransformer(
        transformers=[
            (
                "num_poly",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                std_num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["kecamatan"],
            ),
        ],
        remainder="drop",
    )
    poly_model = Pipeline(steps=[("prep", poly_prep), ("reg", Ridge(alpha=15.0))])
    poly_model.fit(train_df[["kecamatan"] + std_num_cols], y_train_nom)

    models: Dict[str, Any] = {
        MODEL_LOG_LINEAR: log_linear_model,
        MODEL_SIMPLE_LINEAR: simple_linear_model,
        MODEL_MULTIPLE_LINEAR: multiple_linear_model,
        MODEL_POLY: poly_model,
    }

    inf_train = train_df["indeks_inflasi_kumulatif"].to_numpy()
    inf_test = test_df["indeks_inflasi_kumulatif"].to_numpy()

    results: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []
    n_splits = min(5, max(2, len(train_df) // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for name in MODEL_ORDER:
        est = models[name]
        pred_train = _predict_nominal_from_model(name, est, train_df, inf_train)
        pred_test = _predict_nominal_from_model(name, est, test_df, inf_test)

        train_metrics = compute_metrics(y_train_nom, pred_train)
        test_metrics = compute_metrics(y_test_nom, pred_test)

        if name == MODEL_LOG_LINEAR:
            cv_metrics = _compute_log_linear_cv(train_df)
        else:
            cv_cols = ["tahun_relatif"] if name == MODEL_SIMPLE_LINEAR else ["kecamatan"] + std_num_cols
            cv_raw = cross_validate(
                est,
                train_df[cv_cols],
                y_train_nom,
                cv=kf,
                scoring=("r2", "neg_root_mean_squared_error"),
                n_jobs=None,
            )
            cv_metrics = {
                "n_splits": n_splits,
                "cv_r2_mean": round(float(np.mean(cv_raw["test_r2"])), 4),
                "cv_r2_std": round(float(np.std(cv_raw["test_r2"])), 4),
                "cv_rmse_mean": round(float(-np.mean(cv_raw["test_neg_root_mean_squared_error"])), 4),
                "fold_r2": [round(float(v), 4) for v in cv_raw["test_r2"]],
            }

        status = _classify_generalization(
            train_metrics["R2"], cv_metrics["cv_r2_mean"], test_metrics["R2"]
        )

        results[name] = {
            "train_metrics": train_metrics,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "y_test_pred": pred_test,
            "status_generalisasi": status,
        }
        comparison_rows.append(
            {
                "Model Regresi": name,
                "Train R2": train_metrics["R2"],
                f"{n_splits}-Fold CV R2": cv_metrics["cv_r2_mean"],
                "Test R2": test_metrics["R2"],
                "Test MSE": test_metrics["MSE"],
                "Test RMSE (Jt/m²)": test_metrics["RMSE"],
                "Test MAE (Jt/m²)": test_metrics["MAE"],
                "Status": status,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    factor_coefficients_df = log_linear_model.get_macro_effects_df()
    kecamatan_real_cagr = log_linear_model.get_kecamatan_real_cagr()

    return LandForecastBundle(
        df_clean=clean_df,
        audit=audit,
        base_year=base_year,
        last_year=latest_year,
        year_inflation_index=year_inf_index,
        kecamatan_list=kecamatan_list,
        macro_defaults=macro_defaults,
        macro_latest=macro_latest,
        macro_historical_mean=macro_historical_mean,
        kecamatan_macro_defaults=kecamatan_macro_defaults,
        train_df=train_df,
        test_df=test_df,
        models=models,
        results=results,
        comparison_df=comparison_df,
        factor_coefficients_df=factor_coefficients_df,
        kecamatan_real_cagr=kecamatan_real_cagr,
    )


def _compute_future_inflation_index(
    bundle: LandForecastBundle,
    target_year: int,
    assumed_inflation_pct: float,
) -> float:
    """Menghitung indeks inflasi kumulatif relatif terhadap base_year dataset."""
    if target_year in bundle.year_inflation_index:
        return bundle.year_inflation_index[target_year]

    if target_year < bundle.base_year:
        gap = bundle.base_year - target_year
        return 1.0 / ((1.0 + assumed_inflation_pct / 100.0) ** gap)

    last_idx = bundle.year_inflation_index[bundle.last_year]
    gap = target_year - bundle.last_year
    return last_idx * ((1.0 + assumed_inflation_pct / 100.0) ** gap)


def _build_future_feature_frame(
    bundle: LandForecastBundle,
    kecamatan: str,
    years: Iterable[int],
    macro_scenario: Dict[str, float],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Menyiapkan DataFrame fitur untuk tahun-tahun target masa depan."""
    rows = []
    inf_indices = []
    inflasi_pct = float(macro_scenario["inflasi_persen"])
    for y in years:
        rows.append(
            {
                "tahun": int(y),
                "tahun_relatif": int(y) - bundle.base_year,
                "kecamatan": kecamatan,
                "inflasi_persen": inflasi_pct,
                "bi_rate_persen": float(macro_scenario["bi_rate_persen"]),
                "pertumbuhan_pdrb_persen": float(macro_scenario["pertumbuhan_pdrb_persen"]),
                "pertumbuhan_penduduk_persen": float(macro_scenario["pertumbuhan_penduduk_persen"]),
                "indeks_infrastruktur": float(macro_scenario["indeks_infrastruktur"]),
            }
        )
        inf_indices.append(_compute_future_inflation_index(bundle, int(y), inflasi_pct))

    return pd.DataFrame(rows), np.array(inf_indices, dtype=float)


def project_land_horizon(
    bundle: LandForecastBundle,
    kecamatan: str,
    luas_tanah_m2: float = 100.0,
    buy_year: int = 2026,
    horizons: List[int] | None = None,
    custom_buy_price_per_m2_juta: Optional[float] = None,
    macro_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Memproyeksikan harga tanah dari tahun beli hingga puluhan/ratusan tahun ke depan."""
    if luas_tanah_m2 <= 0:
        raise ValueError("luas_tanah_m2 harus lebih besar dari 0.")
    if kecamatan not in bundle.kecamatan_list:
        raise ValueError(
            f"Kecamatan '{kecamatan}' tidak ada dalam dataset. Pilihan: {', '.join(bundle.kecamatan_list)}"
        )

    if horizons is None:
        horizons = [0, 5, 10, 25, 50, 100]
    clean_horizons = sorted({int(h) for h in horizons if int(h) >= 0})
    if 0 not in clean_horizons:
        clean_horizons = [0] + clean_horizons

    macro_scenario = dict(bundle.kecamatan_macro_defaults.get(kecamatan, bundle.macro_defaults))
    if macro_overrides:
        for k, v in macro_overrides.items():
            if k in macro_scenario and v is not None:
                macro_scenario[k] = float(v)

    target_years = [buy_year + h for h in clean_horizons]
    future_df, inf_indices = _build_future_feature_frame(
        bundle, kecamatan, target_years, macro_scenario
    )

    model_preds_per_m2: Dict[str, np.ndarray] = {}
    for m_name in MODEL_ORDER:
        model_preds_per_m2[m_name] = _predict_nominal_from_model(
            m_name,
            bundle.models[m_name],
            future_df,
            inf_indices,
        )

    primary_raw = model_preds_per_m2[MODEL_LOG_LINEAR]
    model_buy_price_m2 = float(primary_raw[0])
    anchor_buy_price_m2 = (
        float(custom_buy_price_per_m2_juta)
        if custom_buy_price_per_m2_juta is not None and custom_buy_price_per_m2_juta > 0
        else model_buy_price_m2
    )
    calibration_ratio = anchor_buy_price_m2 / max(model_buy_price_m2, 1e-9)

    inflasi_rate = float(macro_scenario["inflasi_persen"]) / 100.0
    table_rows: List[Dict[str, Any]] = []
    model_comp_rows: List[Dict[str, Any]] = []

    for idx, h in enumerate(clean_horizons):
        year = target_years[idx]
        nom_m2 = float(primary_raw[idx] * calibration_ratio)
        cum_inf_since_buy = float(inf_indices[idx] / max(inf_indices[0], 1e-9))
        real_m2 = nom_m2 / cum_inf_since_buy

        total_nom_juta = nom_m2 * luas_tanah_m2
        total_real_juta = real_m2 * luas_tanah_m2
        initial_total_juta = anchor_buy_price_m2 * luas_tanah_m2

        multiple_nom = total_nom_juta / initial_total_juta
        multiple_real = total_real_juta / initial_total_juta
        gain_nom_juta = total_nom_juta - initial_total_juta

        if h > 0:
            cagr_nom_pct = ((multiple_nom ** (1.0 / h)) - 1.0) * 100.0
            cagr_real_pct = ((multiple_real ** (1.0 / h)) - 1.0) * 100.0
        else:
            cagr_nom_pct = 0.0
            cagr_real_pct = 0.0

        konservatif_m2 = nom_m2 * ((0.988) ** h)
        optimis_m2 = nom_m2 * ((1.012) ** h)

        table_rows.append(
            {
                "Horizon (+Tahun)": h,
                "Tahun": year,
                "Harga/m² Nominal (Jt Rp)": round(nom_m2, 2),
                "Total Nilai Nominal (Jt Rp)": round(total_nom_juta, 2),
                "Total Nilai Riil Daya Beli Kini (Jt Rp)": round(total_real_juta, 2),
                "Kelipatan Nominal (x)": round(multiple_nom, 2),
                "Kelipatan Riil (x)": round(multiple_real, 2),
                "CAGR Nominal (%/thn)": round(cagr_nom_pct, 2),
                "CAGR Riil (%/thn)": round(cagr_real_pct, 2),
                "Keuntungan Nominal (Jt Rp)": round(gain_nom_juta, 2),
                "Skenario Konservatif Total (Jt Rp)": round(konservatif_m2 * luas_tanah_m2, 2),
                "Skenario Optimis Total (Jt Rp)": round(optimis_m2 * luas_tanah_m2, 2),
            }
        )

        model_row: Dict[str, Any] = {"Horizon (+Tahun)": h, "Tahun": year}
        for m_name in MODEL_ORDER:
            model_row[m_name] = round(float(model_preds_per_m2[m_name][idx] * luas_tanah_m2), 2)
        model_comp_rows.append(model_row)

    return {
        "kecamatan": kecamatan,
        "luas_tanah_m2": float(luas_tanah_m2),
        "buy_year": int(buy_year),
        "model_fair_price_m2_juta": round(model_buy_price_m2, 2),
        "buy_price_m2_juta": round(anchor_buy_price_m2, 2),
        "buy_total_juta": round(anchor_buy_price_m2 * luas_tanah_m2, 2),
        "macro_scenario": macro_scenario,
        "projection_df": pd.DataFrame(table_rows),
        "model_comparison_df": pd.DataFrame(model_comp_rows),
    }
