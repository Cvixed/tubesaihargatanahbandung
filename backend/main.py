"""Backend FastAPI untuk BumiPrice — Sistem Prediksi Harga Tanah & Rumah Bandung.

Menyediakan endpoint REST API tervalidasi Pydantic v2 dengan dokumentasi OpenAPI/Swagger:
- GET  /                    : Antarmuka web BumiPrice (frontend/index.html)
- GET  /health              : Status layanan, model regresi aktif, & status narasi OpenAI
- POST /predict             : Prediksi harga deterministik Scikit-Learn + perbandingan 3 model + kontribusi fitur
- POST /explain-ai          : Narasi analitis (OpenAI Responses API / fallback deterministik akademik)
- GET  /metrics             : Metrik evaluasi (R2, MAE, RMSE, MAPE), Actual vs Predicted, Residual
- GET  /feature-importance  : Koefisien fitur terurut & interpretasi per model regresi
- GET  /eda-summary         : Ringkasan EDA dataset properti Bandung & opsi formulir
- GET  /artifacts/*         : Aset grafik evaluasi dan EDA statis
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:
    from backend.openai_explainer import (
        generate_prediction_explanation,
        is_openai_configured,
    )
except ImportError:  # pragma: no cover - fallback bila dijalankan dari direktori backend/
    from openai_explainer import (
        generate_prediction_explanation,
        is_openai_configured,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("bumiprice.api")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
FRONTEND_HTML = PROJECT_ROOT / "frontend" / "index.html"

FEATURE_COLUMNS = [
    "luas_tanah_m2",
    "luas_bangunan_m2",
    "kamar_tidur",
    "kamar_mandi",
    "kecamatan",
    "sertifikat",
    "tipe_properti",
]

NUMERIC_LABELS_ID = {
    "luas_tanah_m2": "Luas Tanah (m²)",
    "luas_bangunan_m2": "Luas Bangunan (m²)",
    "kamar_tidur": "Kamar Tidur",
    "kamar_mandi": "Kamar Mandi",
}

MIN_PREDICTION_FLOOR_RP = 50_000_000.0

ModelKeyLiteral = Literal[
    "multiple_linear_regression",
    "polynomial_regression",
    "ridge_regression",
]

OPENAPI_TAGS = [
    {
        "name": "Prediction",
        "description": (
            "Prediksi harga tanah dan rumah di Bandung berbasis model regresi Scikit-Learn "
            "yang 100% deterministik (Multiple Linear, Polynomial Degree 2, dan Ridge L2)."
        ),
    },
    {
        "name": "AI Narrative",
        "description": (
            "Penjelasan analitis naratif berbahasa Indonesia berbasis OpenAI Responses API "
            "dengan fallback otomatis ke mesin akademik deterministik bila `OPENAI_API_KEY` tidak aktif."
        ),
    },
    {
        "name": "Evaluation",
        "description": (
            "Metrik evaluasi model regresi (R², MAE, RMSE, MAPE, 5-fold CV, analisis residual, "
            "serta koefisien/feature importance untuk interpretabilitas)."
        ),
    },
    {
        "name": "Analytics",
        "description": (
            "Ringkasan Exploratory Data Analysis (EDA) dataset properti Bandung: statistik per "
            "kecamatan, matriks korelasi, distribusi harga, dan opsi formulir valid."
        ),
    },
    {
        "name": "System",
        "description": "Pemeriksaan kesehatan layanan dan kesiapan artefak machine learning.",
    },
]


def _humanize_feature_name(raw_name: str) -> str:
    """Mengubah nama fitur hasil ColumnTransformer/PolynomialFeatures ke label Indonesia."""
    if raw_name.startswith("num__"):
        token = raw_name[len("num__") :]
        if token in NUMERIC_LABELS_ID:
            return NUMERIC_LABELS_ID[token]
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


def _load_artifacts() -> Dict[str, Any]:
    """Memuat dan memvalidasi kelengkapan seluruh artefak ML saat startup."""
    required_files = [
        ARTIFACTS_DIR / "preprocessor.joblib",
        ARTIFACTS_DIR / "model.joblib",
        ARTIFACTS_DIR / "all_models.joblib",
        ARTIFACTS_DIR / "metrics.json",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise RuntimeError(
            "Artefak ML belum lengkap. Jalankan 'python ml/generate_sample_data.py' lalu "
            "'python ml/train_and_evaluate.py'. File hilang: " + ", ".join(missing)
        )

    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    required_metric_keys = {
        "metadata",
        "best_model_key",
        "best_model_name",
        "selection_criterion",
        "naive_baseline",
        "models",
        "artifact_plots",
        "eda_summary",
    }
    missing_keys = sorted(required_metric_keys - set(metrics_data.keys()))
    if missing_keys:
        raise RuntimeError(
            f"Struktur metrics.json tidak lengkap. Key hilang: {', '.join(missing_keys)}"
        )

    all_models = joblib.load(ARTIFACTS_DIR / "all_models.joblib")
    best_key = metrics_data["best_model_key"]
    if best_key not in all_models or best_key not in metrics_data["models"]:
        raise RuntimeError(
            f"Model terbaik '{best_key}' tidak ditemukan pada all_models.joblib atau metrics.json."
        )

    kecamatan_list = metrics_data.get("eda_summary", {}).get("options", {}).get("kecamatan", [])
    if not kecamatan_list:
        raise RuntimeError("Daftar kecamatan pada eda_summary.options kosong.")

    logger.info(
        "Artefak ML BumiPrice berhasil dimuat (best_model=%s, total_rows=%s, kecamatan=%d).",
        best_key,
        metrics_data["metadata"].get("total_rows"),
        len(kecamatan_list),
    )

    return {
        "preprocessor": joblib.load(ARTIFACTS_DIR / "preprocessor.joblib"),
        "model": joblib.load(ARTIFACTS_DIR / "model.joblib"),
        "all_models": all_models,
        "metrics": metrics_data,
    }


ARTIFACTS = _load_artifacts()
METRICS_DATA: Dict[str, Any] = ARTIFACTS["metrics"]
BEST_MODEL_KEY: str = METRICS_DATA["best_model_key"]
VALID_KECAMATAN: List[str] = METRICS_DATA["eda_summary"]["options"]["kecamatan"]
KECAMATAN_CANONICAL_MAP: Dict[str, str] = {k.lower(): k for k in VALID_KECAMATAN}
KECAMATAN_LOOKUP: Dict[str, Dict[str, Any]] = {
    item["kecamatan"]: item for item in METRICS_DATA["eda_summary"]["by_kecamatan"]
}


# ---------------------------------------------------------------------------
# Pydantic v2 Request & Response Schemas (OpenAPI / Swagger Grade)
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Parameter properti Bandung untuk prediksi harga regresi deterministik."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "kecamatan": "Dago",
                "luas_tanah_m2": 180,
                "luas_bangunan_m2": 210,
                "kamar_tidur": 4,
                "kamar_mandi": 3,
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
                "model_name": None,
            }
        }
    )

    kecamatan: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Nama kecamatan di Bandung (12 kecamatan tersedia pada dataset).",
        examples=["Dago", "Setiabudi", "Buah Batu"],
    )
    luas_tanah_m2: float = Field(
        ...,
        ge=10,
        le=10000,
        allow_inf_nan=False,
        description="Luas tanah dalam meter persegi (m²), rentang 10 hingga 10.000 m².",
        examples=[180.0],
    )
    luas_bangunan_m2: float = Field(
        ...,
        ge=0,
        le=10000,
        allow_inf_nan=False,
        description="Luas bangunan dalam m² (otomatis dinormalisasi ke 0 untuk tipe Tanah).",
        examples=[210.0],
    )
    kamar_tidur: int = Field(
        ...,
        ge=0,
        le=30,
        description="Jumlah kamar tidur (otomatis dinormalisasi ke 0 untuk tipe Tanah).",
        examples=[4],
    )
    kamar_mandi: int = Field(
        ...,
        ge=0,
        le=30,
        description="Jumlah kamar mandi (otomatis dinormalisasi ke 0 untuk tipe Tanah).",
        examples=[3],
    )
    sertifikat: Literal["SHM", "HGB"] = Field(
        ...,
        description="Status legalitas sertifikat properti (SHM atau HGB).",
        examples=["SHM"],
    )
    tipe_properti: Literal["Rumah", "Tanah"] = Field(
        ...,
        description="Jenis properti: Rumah (tanah + bangunan) atau Tanah (kavling kosong).",
        examples=["Rumah"],
    )
    model_name: Optional[ModelKeyLiteral] = Field(
        default=None,
        description=(
            "Opsional: pilih model regresi tertentu. Jika null/kosong, sistem otomatis "
            "menggunakan model terbaik berdasarkan Test RMSE terendah."
        ),
    )

    @field_validator("luas_tanah_m2", "luas_bangunan_m2", mode="after")
    @classmethod
    def ensure_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Nilai numerik harus berupa angka hingga (bukan NaN atau Infinity).")
        return value

    @model_validator(mode="after")
    def validate_domain_rules(self) -> "PredictRequest":
        kec_clean = self.kecamatan.strip()
        canonical_kec = KECAMATAN_CANONICAL_MAP.get(kec_clean.lower())
        if canonical_kec is None:
            raise ValueError(
                f"Kecamatan '{self.kecamatan}' tidak dikenali. Pilihan valid: {', '.join(VALID_KECAMATAN)}"
            )
        self.kecamatan = canonical_kec

        if self.tipe_properti == "Tanah":
            self.luas_bangunan_m2 = 0.0
            self.kamar_tidur = 0
            self.kamar_mandi = 0
        elif self.luas_bangunan_m2 <= 0:
            raise ValueError(
                "Untuk tipe properti 'Rumah', luas_bangunan_m2 harus lebih besar dari 0."
            )

        return self


class ExplainAIRequest(PredictRequest):
    """Parameter permintaan narasi analitis berbasis hasil regresi BumiPrice."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "kecamatan": "Dago",
                "luas_tanah_m2": 180,
                "luas_bangunan_m2": 210,
                "kamar_tidur": 4,
                "kamar_mandi": 3,
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
                "model_name": None,
                "focus_question": "Apakah harga estimasi ini kompetitif dibanding rata-rata Dago?",
            }
        }
    )

    focus_question: Optional[str] = Field(
        default=None,
        max_length=240,
        description=(
            "Opsional: pertanyaan fokus tambahan untuk ditekankan pada narasi interpretasi "
            "(tidak memengaruhi angka prediksi regresi)."
        ),
    )

    @field_validator("focus_question", mode="after")
    @classmethod
    def clean_focus_question(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class HealthResponse(BaseModel):
    """Status kesehatan layanan BumiPrice API."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "project": "BumiPrice",
                "best_model_key": "polynomial_regression",
                "best_model_name": "Polynomial Regression (Degree 2)",
                "dataset_rows": 500,
                "openai_narrative_enabled": False,
            }
        }
    )

    status: Literal["ok"] = Field(..., description="Status operasional API.")
    project: str = Field(..., description="Nama proyek layanan.")
    best_model_key: str = Field(..., description="Identifier internal model regresi terbaik.")
    best_model_name: str = Field(..., description="Nama tampilan model regresi terbaik.")
    dataset_rows: int = Field(..., ge=1, description="Total baris data latih+uji pada dataset aktif.")
    openai_narrative_enabled: bool = Field(
        default=False,
        description="Bernilai true apabila OPENAI_API_KEY terkonfigurasi untuk narasi OpenAI Responses API.",
    )


class ActiveModelInfo(BaseModel):
    """Ringkasan performa model regresi yang digunakan untuk prediksi."""

    key: str = Field(..., description="Identifier internal model regresi aktif.")
    display_name: str = Field(..., description="Nama lengkap model regresi aktif.")
    is_best_model: bool = Field(..., description="Menandakan apakah model ini adalah model terbaik.")
    test_r2: float = Field(..., description="Skor R² pada data uji (test split 20%).")
    test_mae_rp: float = Field(..., description="Mean Absolute Error (MAE) data uji dalam Rupiah.")
    test_rmse_rp: float = Field(..., description="Root Mean Squared Error (RMSE) data uji dalam Rupiah.")
    test_mape_pct: float = Field(..., description="Mean Absolute Percentage Error (MAPE) data uji (%).")


class ConfidenceRangeInfo(BaseModel):
    """Rentang estimasi harga berbasis ±MAE model regresi aktif."""

    low_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Batas bawah estimasi (prediksi - MAE, minimum Rp 50 Juta).",
    )
    high_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Batas atas estimasi (prediksi + MAE).",
    )
    margin_mae_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Margin ketidakpastian (±MAE) dalam Rupiah.",
    )


class KecamatanBenchmark(BaseModel):
    """Statistik benchmark harga properti pada satu kecamatan di Bandung."""

    kecamatan: str = Field(..., description="Nama kecamatan di Bandung.")
    count: int = Field(..., ge=1, description="Jumlah sampel properti pada kecamatan tersebut.")
    avg_price_rp: float = Field(..., description="Rata-rata harga properti kecamatan (Rp).")
    median_price_rp: float = Field(..., description="Median harga properti kecamatan (Rp).")
    min_price_rp: float = Field(..., description="Harga minimum pada kecamatan (Rp).")
    max_price_rp: float = Field(..., description="Harga maksimum pada kecamatan (Rp).")
    avg_price_per_m2_rp: float = Field(..., description="Rata-rata harga per m² tanah pada kecamatan (Rp/m²).")
    avg_luas_tanah_m2: float = Field(..., description="Rata-rata luas tanah properti pada kecamatan (m²).")


class ModelComparisonItem(BaseModel):
    """Hasil prediksi pembanding dari masing-masing model regresi."""

    model_key: str = Field(..., description="Identifier internal model regresi.")
    display_name: str = Field(..., description="Nama lengkap model regresi.")
    short_name: str = Field(..., description="Nama ringkas model untuk tampilan UI.")
    role: str = Field(..., description="Peran model dalam eksperimen akademik.")
    is_best: bool = Field(..., description="Bernilai true untuk model terbaik berdasarkan Test RMSE.")
    is_selected: bool = Field(..., description="Bernilai true untuk model yang dipilih pada request ini.")
    predicted_price_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Estimasi harga oleh model ini (Rp).",
    )
    test_r2: float = Field(..., allow_inf_nan=False, description="Skor Test R² model.")
    test_mape: float = Field(..., allow_inf_nan=False, description="Skor Test MAPE model (%).")


class FeatureContribution(BaseModel):
    """Kontribusi lokal satu fitur terhadap nilai estimasi harga."""

    raw_feature: str = Field(..., description="Nama fitur internal hasil preprocessing.")
    label: str = Field(..., description="Label fitur berbahasa Indonesia yang mudah dibaca.")
    impact_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Kontribusi fitur bertanda (+ menaikkan / - menurunkan) dalam Rp.",
    )
    abs_impact_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Nilai absolut kontribusi fitur dalam Rp.",
    )


class PredictionExplanation(BaseModel):
    """Dekomposisi matematis (intercept + kontribusi fitur teratas + sisa kontribusi) untuk satu prediksi."""

    intercept_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Nilai dasar (intercept) model regresi dalam Rupiah.",
    )
    top_contributions: List[FeatureContribution] = Field(
        ...,
        description="Daftar hingga 8 kontribusi fitur terbesar (diurutkan berdasarkan |impact_rp|).",
    )
    other_contributions_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description=(
            "Akumulasi kontribusi fitur aktif lainnya di luar 8 fitur teratas (Rp), sehingga "
            "intercept_rp + sum(top_contributions) + other_contributions_rp == raw_prediction_rp."
        ),
    )
    raw_prediction_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Nilai prediksi mentah model regresi sebelum pembatasan batas minimum (Rp).",
    )


class PredictResponse(BaseModel):
    """Respons lengkap prediksi harga properti Bandung berbasis Scikit-Learn."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "input": {
                    "kecamatan": "Dago",
                    "luas_tanah_m2": 180.0,
                    "luas_bangunan_m2": 210.0,
                    "kamar_tidur": 4,
                    "kamar_mandi": 3,
                    "sertifikat": "SHM",
                    "tipe_properti": "Rumah",
                    "model_name": None,
                },
                "active_model": {
                    "key": "polynomial_regression",
                    "display_name": "Polynomial Regression (Degree 2)",
                    "is_best_model": True,
                    "test_r2": 0.9612,
                    "test_mae_rp": 185000000.0,
                    "test_rmse_rp": 247000000.0,
                    "test_mape_pct": 6.42,
                },
                "predicted_price_rp": 4650000000.0,
                "confidence_range_rp": {
                    "low_rp": 4465000000.0,
                    "high_rp": 4835000000.0,
                    "margin_mae_rp": 185000000.0,
                },
                "price_per_m2_tanah_rp": 25833333.0,
                "kecamatan_benchmark": {
                    "kecamatan": "Dago",
                    "count": 36,
                    "avg_price_rp": 4189000000.0,
                    "median_price_rp": 3792500000.0,
                    "min_price_rp": 1786000000.0,
                    "max_price_rp": 8701000000.0,
                    "avg_price_per_m2_rp": 24893978.0,
                    "avg_luas_tanah_m2": 185.3,
                },
                "model_comparisons": [],
                "explanation": {
                    "intercept_rp": 2940880258.0,
                    "top_contributions": [],
                    "other_contributions_rp": 0.0,
                    "raw_prediction_rp": 4650000000.0,
                },
                "warning": None,
            }
        }
    )

    input: Dict[str, Any] = Field(..., description="Payload input yang telah dinormalisasi & divalidasi.")
    active_model: ActiveModelInfo = Field(..., description="Informasi & metrik model regresi yang dipakai.")
    predicted_price_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Estimasi harga properti deterministik (Rp).",
    )
    confidence_range_rp: ConfidenceRangeInfo = Field(..., description="Rentang estimasi ±MAE.")
    price_per_m2_tanah_rp: float = Field(
        ...,
        allow_inf_nan=False,
        description="Estimasi harga efektif per m² luas tanah (Rp/m²).",
    )
    kecamatan_benchmark: Optional[KecamatanBenchmark] = Field(
        default=None,
        description="Benchmark statistik historis kecamatan properti pada dataset.",
    )
    model_comparisons: List[ModelComparisonItem] = Field(
        ...,
        description="Perbandingan prediksi dari ketiga model regresi (Multiple Linear, Polynomial, Ridge).",
    )
    explanation: PredictionExplanation = Field(
        ...,
        description="Penjelasan dekomposisi koefisien lokal (intercept dan top feature contributions).",
    )
    warning: Optional[str] = Field(
        default=None,
        description="Peringatan opsional bila input berada di luar rentang data latih tipikal.",
    )


class ExplainAIResponse(BaseModel):
    """Respons narasi analitis untuk menginterpretasikan hasil prediksi regresi."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "narrative_summary": (
                    "Berdasarkan model regresi deterministik Polynomial Regression (Degree 2) "
                    "(Test R² = 0.9612, MAPE = 6.42%), Rumah di Kecamatan Dago (LT 180 m², LB 210 m², "
                    "4 KT/3 KM, sertifikat SHM) diestimasi bernilai Rp 4,65 Miliar..."
                ),
                "bullet_insights": [
                    "Posisi vs Benchmark Dago: Estimasi Rp 4,65 Miliar dibandingkan rata-rata kecamatan Rp 4,19 Miliar.",
                    "Faktor Pendorong Harga Utama: Kecamatan: Dago (+Rp 1,14 Miliar), Luas Bangunan (m²) (+Rp 420,0 Juta).",
                ],
                "model_comparison_note": (
                    "Ketiga model regresi menunjukkan konsensus sangat konsisten dengan selisih di bawah 5%."
                ),
                "source": "deterministic_academic_engine",
                "model_used_for_narrative": "deterministic-academic-engine-v1",
                "predicted_price_rp": 4650000000.0,
                "active_model_key": "polynomial_regression",
                "active_model_name": "Polynomial Regression (Degree 2)",
            }
        }
    )

    narrative_summary: str = Field(
        ...,
        description="Ringkasan naratif 2-3 kalimat mengenai estimasi harga dan konteks pasar.",
    )
    bullet_insights: List[str] = Field(
        ...,
        description="Daftar poin analisis data-grounded (benchmark, faktor positif/negatif, rentang ±MAE).",
    )
    model_comparison_note: str = Field(
        ...,
        description="Ringkasan perbandingan konsensus antara Multiple Linear, Polynomial Degree 2, dan Ridge L2.",
    )
    source: Literal["openai_responses_api", "deterministic_academic_engine"] = Field(
        ...,
        description=(
            "Sumber penyusun narasi: 'openai_responses_api' bila memakai OpenAI Responses API, "
            "atau 'deterministic_academic_engine' pada mode offline/fallback."
        ),
    )
    model_used_for_narrative: str = Field(
        ...,
        description="Identifier model/mesin penyusun narasi (mis. 'gpt-4.1-mini' atau 'deterministic-academic-engine-v1').",
    )
    predicted_price_rp: float = Field(
        ...,
        description="Angka estimasi harga deterministik dari Scikit-Learn yang dinarasikan (Rp).",
    )
    active_model_key: str = Field(
        ...,
        description="Identifier model regresi Scikit-Learn yang menghitung estimasi harga.",
    )
    active_model_name: str = Field(
        ...,
        description="Nama lengkap model regresi Scikit-Learn yang menghitung estimasi harga.",
    )


class DatasetMetadata(BaseModel):
    """Metadata dataset dan konfigurasi split eksperimen ML."""

    project: str
    generated_at_utc: str
    dataset_path: str
    total_rows: int
    train_rows: int
    test_rows: int
    split_ratio: str
    cv_folds: int
    numeric_features: List[str]
    categorical_features: List[str]
    target_column: str


class MetricScores(BaseModel):
    """Empat metrik evaluasi utama regresi."""

    r2: float = Field(..., description="Koefisien determinasi (R²).")
    mae: float = Field(..., description="Mean Absolute Error (Rp).")
    rmse: float = Field(..., description="Root Mean Squared Error (Rp).")
    mape: float = Field(..., description="Mean Absolute Percentage Error (%).")


class NaiveBaselineInfo(BaseModel):
    """Pembanding baseline naif (DummyRegressor strategi mean)."""

    display_name: str
    test_metrics: MetricScores


class SummaryTableRow(BaseModel):
    """Baris ringkasan perbandingan performa satu model regresi."""

    key: str
    display_name: str
    short_name: str
    role: str
    is_best: bool
    hyperparams: Dict[str, Any]
    train_r2: float
    test_r2: float
    overfitting_gap_r2: float
    cv_r2_mean: float
    cv_r2_std: float
    mae: float
    rmse: float
    mape: float


class CvMetrics(BaseModel):
    """Hasil 5-fold Cross-Validation pada data latih."""

    cv_r2_mean: float
    cv_r2_std: float
    cv_rmse_mean: float
    cv_mae_mean: float


class ResidualStats(BaseModel):
    """Statistik deskriptif residual (Aktual - Prediksi) pada data uji."""

    mean: float
    std: float
    min: float
    max: float
    median: float


class SliceMetricTipe(BaseModel):
    """Evaluasi error tersegmen berdasarkan tipe properti."""

    segment: str
    count: int
    r2: Optional[float] = None
    mae: float
    rmse: float
    mape: float


class SliceMetricKecamatan(BaseModel):
    """Evaluasi error tersegmen berdasarkan kecamatan."""

    kecamatan: str
    count: int
    mae: float
    rmse: float
    mape: float


class SliceMetrics(BaseModel):
    """Kumpulan metrik evaluasi per segmen properti dan lokasi."""

    by_tipe_properti: List[SliceMetricTipe]
    by_kecamatan: List[SliceMetricKecamatan]


class CoefficientItem(BaseModel):
    """Satu koefisien fitur regresi beserta arah pengaruhnya."""

    raw_feature: str = Field(..., description="Nama fitur internal hasil encoding/polinomial.")
    label: str = Field(..., description="Label fitur berbahasa Indonesia.")
    group: str = Field(..., description="Kelompok fitur (Numerik/Interaksi atau Kategorikal).")
    coefficient: float = Field(..., description="Nilai koefisien terstandardisasi (Rp).")
    abs_coefficient: float = Field(..., description="Magnitudo absolut koefisien (Rp).")
    direction: Literal["positif", "negatif"] = Field(..., description="Arah pengaruh koefisien terhadap harga.")
    raw_unit_effect_rp: Optional[float] = Field(
        default=None,
        description="Efek marjinal per 1 satuan asli (untuk fitur numerik linear).",
    )


class TestPredictionItem(BaseModel):
    """Satu titik evaluasi Actual vs Predicted pada data uji."""

    actual_rp: float
    predicted_rp: float
    residual_rp: float
    error_pct: float
    kecamatan: str
    tipe_properti: str
    sertifikat: str
    luas_tanah_m2: float
    luas_bangunan_m2: float


class ModelEvaluationDetail(BaseModel):
    """Detail evaluasi komprehensif untuk satu model regresi."""

    key: str
    display_name: str
    short_name: str
    role: str
    is_polynomial: bool
    description: str
    hyperparams: Dict[str, Any]
    train_metrics: MetricScores
    test_metrics: MetricScores
    overfitting_gap_r2: float
    cv_metrics: CvMetrics
    residual_stats: ResidualStats
    slice_metrics: SliceMetrics
    intercept: float
    coefficients: List[CoefficientItem]
    test_predictions: List[TestPredictionItem]


class MetricsResponse(BaseModel):
    """Respons metrik evaluasi lengkap seluruh model regresi BumiPrice."""

    metadata: DatasetMetadata
    best_model_key: str
    best_model_name: str
    selection_criterion: str
    naive_baseline: NaiveBaselineInfo
    summary_table: List[SummaryTableRow]
    models: Dict[str, ModelEvaluationDetail]
    artifact_plots: Dict[str, str]


class AvailableModelItem(BaseModel):
    """Pilihan model regresi yang tersedia untuk inspeksi koefisien."""

    key: str
    display_name: str
    is_best: bool


class FeatureImportanceResponse(BaseModel):
    """Respons interpretabilitas koefisien fitur untuk satu model regresi."""

    model_key: str
    display_name: str
    is_best_model: bool
    is_polynomial: bool
    intercept_rp: float
    coefficients: List[CoefficientItem]
    available_models: List[AvailableModelItem]


class EdaAudit(BaseModel):
    """Hasil audit kualitas data (baris duplikat, missing values, invalid rows)."""

    raw_rows: int
    clean_rows: int
    dropped_invalid_rows: int
    duplicate_rows: int
    total_missing_values: int
    missing_per_column: Dict[str, int]


class EdaOverview(BaseModel):
    """Statistik deskriptif global dataset properti Bandung."""

    total_samples: int
    avg_price_rp: float
    median_price_rp: float
    min_price_rp: float
    max_price_rp: float
    std_price_rp: float
    avg_luas_tanah_m2: float
    avg_luas_bangunan_m2: float


class EdaOptions(BaseModel):
    """Daftar nilai kategorikal valid untuk formulir input frontend."""

    kecamatan: List[str]
    sertifikat: List[str]
    tipe_properti: List[str]


class TipePropertiStat(BaseModel):
    """Ringkasan statistik harga berdasarkan tipe properti."""

    tipe_properti: str
    count: int
    avg_price_rp: float
    median_price_rp: float


class SertifikatStat(BaseModel):
    """Ringkasan statistik harga berdasarkan jenis sertifikat."""

    sertifikat: str
    count: int
    avg_price_rp: float
    median_price_rp: float


class CorrelationMatrix(BaseModel):
    """Matriks korelasi Pearson antar fitur numerik dan harga target."""

    columns: List[str]
    labels: List[str]
    matrix: List[List[float]]


class PriceHistogramBin(BaseModel):
    """Satu bin histogram distribusi harga properti (dalam Miliar Rp)."""

    range_label: str
    bin_start_b: float
    bin_end_b: float
    count: int


class EdaSummaryResponse(BaseModel):
    """Respons ringkasan Exploratory Data Analysis (EDA) dataset BumiPrice."""

    metadata: DatasetMetadata
    audit: EdaAudit
    overview: EdaOverview
    options: EdaOptions
    by_kecamatan: List[KecamatanBenchmark]
    by_tipe_properti: List[TipePropertiStat]
    by_sertifikat: List[SertifikatStat]
    correlation: CorrelationMatrix
    price_histogram: List[PriceHistogramBin]


# ---------------------------------------------------------------------------
# FastAPI Application Setup & Defense-in-Depth Exception Handlers
# ---------------------------------------------------------------------------

app = FastAPI(
    title="BumiPrice API",
    summary="Sistem Prediksi Harga Tanah & Rumah di Bandung berbasis Regresi Scikit-Learn",
    description=(
        "API akademik **BumiPrice** untuk valuasi harga tanah dan rumah di 12 kecamatan "
        "Kota/Kabupaten Bandung.\n\n"
        "### Prinsip Arsitektur\n"
        "- **Prediksi Inti (`POST /predict`)**: 100% deterministik menggunakan model regresi "
        "Scikit-Learn (*Multiple Linear Regression*, *Polynomial Regression Degree 2*, dan "
        "*Ridge Regression L2*).\n"
        "- **Narasi Analitis (`POST /explain-ai`)**: Lapisan interpretasi opsional berbasis "
        "**OpenAI Responses API** (`POST /v1/responses`) dengan fallback otomatis ke mesin "
        "akademik deterministik agar aplikasi tetap berjalan penuh tanpa API key berbayar."
    ),
    version="1.1.0",
    openapi_tags=OPENAPI_TAGS,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ARTIFACTS_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")


def _make_json_safe(value: Any) -> Any:
    """Mengubah nilai non-JSON-compliant (NaN, Inf, Exception, dll.) secara rekursif agar aman diserialisasi."""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _sanitize_validation_errors(raw_errors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Memastikan seluruh detail error Pydantic aman diserialisasi ke JSON ketat (RFC 8259)."""
    return [_make_json_safe(dict(err)) for err in raw_errors]


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Mengembalikan respons 422 yang rapi, informatif dalam bahasa Indonesia, & backward-compatible."""
    errors = _sanitize_validation_errors(list(exc.errors()))
    first_msg = errors[0].get("msg", "Data masukan tidak valid.") if errors else "Data masukan tidak valid."
    logger.warning(
        "Validasi request gagal pada %s %s: %s",
        request.method,
        request.url.path,
        first_msg,
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": f"Input tidak valid: {first_msg}",
            "detail": errors,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Menangani galat tak terduga tanpa membocorkan stack trace internal ke klien."""
    logger.exception("Galat internal pada %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "Terjadi kesalahan internal pada server BumiPrice. Silakan coba kembali.",
        },
    )


# ---------------------------------------------------------------------------
# Core Deterministic Scikit-Learn Prediction Engine
# ---------------------------------------------------------------------------


def _predict_with_preprocessor_and_model(
    preprocessor: Any,
    regressor: Any,
    input_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Menjalankan transformasi fitur, prediksi regresi, dan dekomposisi kontribusi lokal."""
    transformed = preprocessor.transform(input_df)
    raw_pred = float(regressor.predict(transformed)[0])
    feature_names = list(preprocessor.get_feature_names_out())
    coefs = np.asarray(regressor.coef_, dtype=float)
    row_vec = np.asarray(transformed[0], dtype=float)
    intercept_val = float(regressor.intercept_)

    contributions: List[Dict[str, Any]] = []
    for raw_name, coef_val, x_val in zip(feature_names, coefs, row_vec):
        impact = float(coef_val * x_val)
        # Sertakan fitur yang aktif (non-nol) atau fitur numerik utama
        if abs(x_val) > 1e-9 or raw_name.startswith("num__"):
            contributions.append(
                {
                    "raw_feature": raw_name,
                    "label": _humanize_feature_name(raw_name),
                    "impact_rp": round(impact, 0),
                    "abs_impact_rp": round(abs(impact), 0),
                }
            )

    contributions.sort(key=lambda c: c["abs_impact_rp"], reverse=True)
    top_contributions = contributions[:8]
    intercept_rounded = round(intercept_val, 0)
    raw_pred_rounded = round(raw_pred, 0)
    top_sum = sum(c["impact_rp"] for c in top_contributions)
    other_contributions_rp = round(raw_pred_rounded - intercept_rounded - top_sum, 0)

    return {
        "raw_prediction_rp": raw_pred,
        "raw_prediction_rounded_rp": raw_pred_rounded,
        "intercept_rp": intercept_rounded,
        "top_contributions": top_contributions,
        "other_contributions_rp": other_contributions_rp,
    }


def _compute_regression_prediction(payload: PredictRequest) -> Dict[str, Any]:
    """Menghitung prediksi harga 100% deterministik via Scikit-Learn (shared by /predict & /explain-ai)."""
    active_key = payload.model_name or BEST_MODEL_KEY
    if active_key not in ARTIFACTS["all_models"]:
        raise HTTPException(status_code=400, detail=f"Model '{active_key}' tidak tersedia.")

    input_df = pd.DataFrame(
        [
            {
                "luas_tanah_m2": float(payload.luas_tanah_m2),
                "luas_bangunan_m2": float(payload.luas_bangunan_m2),
                "kamar_tidur": int(payload.kamar_tidur),
                "kamar_mandi": int(payload.kamar_mandi),
                "kecamatan": payload.kecamatan,
                "sertifikat": payload.sertifikat,
                "tipe_properti": payload.tipe_properti,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    # Gunakan preprocessor.joblib & model.joblib untuk model terbaik, atau pipeline terpilih
    if active_key == BEST_MODEL_KEY:
        active_pre = ARTIFACTS["preprocessor"]
        active_reg = ARTIFACTS["model"]
    else:
        selected_pipe = ARTIFACTS["all_models"][active_key]
        active_pre = selected_pipe.named_steps["preprocessor"]
        active_reg = selected_pipe.named_steps["regressor"]

    active_result = _predict_with_preprocessor_and_model(active_pre, active_reg, input_df)
    raw_pred = active_result["raw_prediction_rp"]

    if not math.isfinite(raw_pred):
        raise HTTPException(
            status_code=422,
            detail="Kombinasi input menghasilkan nilai numerik tidak valid pada model regresi.",
        )

    warning_msg: Optional[str] = None
    if raw_pred < MIN_PREDICTION_FLOOR_RP:
        predicted_rp = MIN_PREDICTION_FLOOR_RP
        warning_msg = (
            "Input berada di luar rentang data latih tipikal; hasil prediksi disesuaikan "
            "ke batas minimum wajar Rp 50 Juta."
        )
    else:
        predicted_rp = round(raw_pred, 0)

    active_model_meta = METRICS_DATA["models"][active_key]
    active_mae = float(active_model_meta["test_metrics"]["mae"])
    low_bound = max(MIN_PREDICTION_FLOOR_RP, round(predicted_rp - active_mae, 0))
    high_bound = round(predicted_rp + active_mae, 0)

    # Perbandingan prediksi dari ke-3 model regresi
    model_comparisons: List[Dict[str, Any]] = []
    for m_key, pipe in ARTIFACTS["all_models"].items():
        m_pred = float(pipe.predict(input_df)[0])
        if not math.isfinite(m_pred):
            raise HTTPException(
                status_code=422,
                detail=f"Model '{m_key}' menghasilkan nilai prediksi numerik tidak valid.",
            )
        m_pred_clamped = max(MIN_PREDICTION_FLOOR_RP, round(m_pred, 0))
        m_info = METRICS_DATA["models"][m_key]
        model_comparisons.append(
            {
                "model_key": m_key,
                "display_name": m_info["display_name"],
                "short_name": m_info["short_name"],
                "role": m_info["role"],
                "is_best": m_key == BEST_MODEL_KEY,
                "is_selected": m_key == active_key,
                "predicted_price_rp": m_pred_clamped,
                "test_r2": m_info["test_metrics"]["r2"],
                "test_mape": m_info["test_metrics"]["mape"],
            }
        )

    price_per_m2_tanah = round(predicted_rp / payload.luas_tanah_m2, 0)
    if not math.isfinite(price_per_m2_tanah):
        raise HTTPException(
            status_code=422,
            detail="Perhitungan harga per m² tanah menghasilkan nilai numerik tidak valid.",
        )
    kec_benchmark = KECAMATAN_LOOKUP.get(payload.kecamatan)

    # Pastikan dict `input` selalu memuat 8 field standar PredictRequest (tanpa field ekstra subclass)
    normalized_input = {
        "kecamatan": payload.kecamatan,
        "luas_tanah_m2": float(payload.luas_tanah_m2),
        "luas_bangunan_m2": float(payload.luas_bangunan_m2),
        "kamar_tidur": int(payload.kamar_tidur),
        "kamar_mandi": int(payload.kamar_mandi),
        "sertifikat": payload.sertifikat,
        "tipe_properti": payload.tipe_properti,
        "model_name": payload.model_name,
    }

    return {
        "input": normalized_input,
        "active_model": {
            "key": active_key,
            "display_name": active_model_meta["display_name"],
            "is_best_model": active_key == BEST_MODEL_KEY,
            "test_r2": active_model_meta["test_metrics"]["r2"],
            "test_mae_rp": active_mae,
            "test_rmse_rp": active_model_meta["test_metrics"]["rmse"],
            "test_mape_pct": active_model_meta["test_metrics"]["mape"],
        },
        "predicted_price_rp": predicted_rp,
        "confidence_range_rp": {
            "low_rp": low_bound,
            "high_rp": high_bound,
            "margin_mae_rp": round(active_mae, 0),
        },
        "price_per_m2_tanah_rp": price_per_m2_tanah,
        "kecamatan_benchmark": kec_benchmark,
        "model_comparisons": model_comparisons,
        "explanation": {
            "intercept_rp": active_result["intercept_rp"],
            "top_contributions": active_result["top_contributions"],
            "other_contributions_rp": active_result["other_contributions_rp"],
            "raw_prediction_rp": active_result["raw_prediction_rounded_rp"],
        },
        "warning": warning_msg,
    }


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Menyajikan antarmuka web BumiPrice."""
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="File frontend/index.html tidak ditemukan.")
    return FileResponse(FRONTEND_HTML)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Cek status kesehatan layanan",
    description="Mengembalikan status operasional BumiPrice API, model regresi terbaik aktif, jumlah data, serta kesiapan narasi OpenAI.",
)
def health_check() -> HealthResponse:
    """Endpoint pemeriksaan kesehatan layanan."""
    return HealthResponse(
        status="ok",
        project="BumiPrice",
        best_model_key=BEST_MODEL_KEY,
        best_model_name=METRICS_DATA["best_model_name"],
        dataset_rows=METRICS_DATA["metadata"]["total_rows"],
        openai_narrative_enabled=is_openai_configured(),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Prediksi harga properti Bandung (Regresi Scikit-Learn)",
    description=(
        "Menghitung estimasi harga tanah/rumah di Bandung secara **100% deterministik** "
        "menggunakan pipeline regresi Scikit-Learn, lengkap dengan rentang kepercayaan ±MAE, "
        "benchmark kecamatan, perbandingan 3 model regresi, dan kontribusi fitur lokal."
    ),
)
def predict_price(payload: PredictRequest) -> Dict[str, Any]:
    """Memprediksi harga tanah/rumah di Bandung beserta perbandingan 3 model & penjelasan fitur."""
    return _compute_regression_prediction(payload)


@app.post(
    "/explain-ai",
    response_model=ExplainAIResponse,
    tags=["AI Narrative"],
    summary="Narasi analitis hasil prediksi regresi (OpenAI Responses API / Fallback Deterministik)",
    description=(
        "Menjalankan prediksi regresi Scikit-Learn yang identik dengan `POST /predict`, lalu "
        "menyusun narasi analitis berbahasa Indonesia yang menjelaskan estimasi, posisi terhadap "
        "benchmark kecamatan, kontribusi fitur positif/negatif, dan konsensus 3 model. "
        "Memakai **OpenAI Responses API** bila `OPENAI_API_KEY` aktif, atau otomatis fallback ke "
        "`deterministic_academic_engine` saat offline."
    ),
)
def explain_prediction_ai(payload: ExplainAIRequest) -> ExplainAIResponse:
    """Menghasilkan narasi interpretatif grounded dari output regresi Scikit-Learn."""
    prediction = _compute_regression_prediction(payload)
    narrative = generate_prediction_explanation(
        prediction=prediction,
        focus_question=payload.focus_question,
    )
    return ExplainAIResponse(
        narrative_summary=narrative["narrative_summary"],
        bullet_insights=narrative["bullet_insights"],
        model_comparison_note=narrative["model_comparison_note"],
        source=narrative["source"],
        model_used_for_narrative=narrative["model_used_for_narrative"],
        predicted_price_rp=prediction["predicted_price_rp"],
        active_model_key=prediction["active_model"]["key"],
        active_model_name=prediction["active_model"]["display_name"],
    )


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Evaluation"],
    summary="Metrik evaluasi lengkap 3 model regresi",
    description=(
        "Mengembalikan metrik evaluasi komprehensif (R², MAE, RMSE, MAPE, 5-Fold CV, overfitting gap), "
        "perbandingan terhadap Naive Mean Baseline, pasangan data Actual vs Predicted, statistik residual, "
        "slice metrics, dan tautan grafik artefak."
    ),
)
def get_metrics() -> Dict[str, Any]:
    """Mengembalikan metrik evaluasi lengkap, Actual vs Predicted, dan Residual Plot data."""
    summary_table = []
    for key, m in METRICS_DATA["models"].items():
        summary_table.append(
            {
                "key": key,
                "display_name": m["display_name"],
                "short_name": m["short_name"],
                "role": m["role"],
                "is_best": key == BEST_MODEL_KEY,
                "hyperparams": m["hyperparams"],
                "train_r2": m["train_metrics"]["r2"],
                "test_r2": m["test_metrics"]["r2"],
                "overfitting_gap_r2": m["overfitting_gap_r2"],
                "cv_r2_mean": m["cv_metrics"]["cv_r2_mean"],
                "cv_r2_std": m["cv_metrics"]["cv_r2_std"],
                "mae": m["test_metrics"]["mae"],
                "rmse": m["test_metrics"]["rmse"],
                "mape": m["test_metrics"]["mape"],
            }
        )

    return {
        "metadata": METRICS_DATA["metadata"],
        "best_model_key": BEST_MODEL_KEY,
        "best_model_name": METRICS_DATA["best_model_name"],
        "selection_criterion": METRICS_DATA["selection_criterion"],
        "naive_baseline": METRICS_DATA["naive_baseline"],
        "summary_table": summary_table,
        "models": METRICS_DATA["models"],
        "artifact_plots": METRICS_DATA["artifact_plots"],
    }


@app.get(
    "/feature-importance",
    response_model=FeatureImportanceResponse,
    tags=["Evaluation"],
    summary="Koefisien fitur & interpretabilitas model regresi",
    description=(
        "Mengembalikan nilai intercept dan daftar koefisien terurut berdasarkan magnitudo absolut "
        "untuk menganalisis faktor paling berpengaruh terhadap harga properti Bandung."
    ),
)
def get_feature_importance(
    model: Optional[str] = Query(
        default=None,
        description="Key model: multiple_linear_regression, polynomial_regression, atau ridge_regression.",
        examples=["polynomial_regression"],
    )
) -> Dict[str, Any]:
    """Mengembalikan daftar koefisien fitur untuk interpretabilitas model regresi."""
    target_key = model or BEST_MODEL_KEY
    if target_key not in METRICS_DATA["models"]:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{target_key}' tidak ditemukan. Pilihan valid: {list(METRICS_DATA['models'].keys())}",
        )

    model_data = METRICS_DATA["models"][target_key]
    return {
        "model_key": target_key,
        "display_name": model_data["display_name"],
        "is_best_model": target_key == BEST_MODEL_KEY,
        "is_polynomial": model_data["is_polynomial"],
        "intercept_rp": model_data["intercept"],
        "coefficients": model_data["coefficients"],
        "available_models": [
            {"key": k, "display_name": v["display_name"], "is_best": k == BEST_MODEL_KEY}
            for k, v in METRICS_DATA["models"].items()
        ],
    }


@app.get(
    "/eda-summary",
    response_model=EdaSummaryResponse,
    tags=["Analytics"],
    summary="Ringkasan EDA dataset properti Bandung",
    description=(
        "Mengembalikan hasil audit data, statistik global harga, agregasi per 12 kecamatan, "
        "per tipe properti, per sertifikat, matriks korelasi Pearson, histogram harga, "
        "serta daftar opsi formulir valid."
    ),
)
def get_eda_summary() -> Dict[str, Any]:
    """Mengembalikan statistik EDA dataset properti Bandung dan opsi input valid."""
    return {
        "metadata": METRICS_DATA["metadata"],
        **METRICS_DATA["eda_summary"],
    }
