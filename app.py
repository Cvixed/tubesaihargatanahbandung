"""BumiPrice — Aplikasi Web Prediksi Harga Tanah & Rumah di Bandung (100% Python + Streamlit).

Dirancang sesuai materi kuliah Pengenalan Pola berbasis Pembelajaran Mesin:
- 4 Algoritma Regresi Wajib: Regresi Linier Sederhana, Regresi Linier Berganda (Model Utama),
  Regresi Polinomial (Degree 2), dan Support Vector Regression (SVR kernel RBF).
- Pembagian Data Training (80%) & Data Testing / Unseen Data (20%) + 5-Fold Cross-Validation.
- 4 Metrik Evaluasi Wajib: MSE, RMSE, MAE, dan R-Squared (R²).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from model_pipeline import (
    DEFAULT_DATASET_PATH,
    MODEL_MULTIPLE,
    MODEL_ORDER,
    MODEL_SIMPLE,
    NUMERIC_FEATURES,
    PRIMARY_MODEL_NAME,
    TARGET_COL,
    PipelineBundle,
    predict_property,
    train_and_evaluate_all,
)


st.set_page_config(
    page_title="BumiPrice — Prediksi Harga Properti Bandung",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling ringan dan rapi agar nyaman dibaca saat presentasi kelas / UAS
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .bp-header {
        border-top: 4px solid #1B4D7E;
        background-color: #FFFFFF;
        border-left: 1px solid #DCE3EC;
        border-right: 1px solid #DCE3EC;
        border-bottom: 1px solid #DCE3EC;
        border-radius: 6px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .bp-header h1 {
        margin: 0;
        font-size: 1.65rem;
        color: #15202B;
        font-weight: 700;
    }
    .bp-header p {
        margin: 0.35rem 0 0 0;
        color: #52606D;
        font-size: 0.92rem;
    }
    .bp-card {
        background-color: #F8FAFC;
        border: 1px solid #DCE3EC;
        border-left: 4px solid #1B4D7E;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .bp-price-big {
        font-size: 2rem;
        font-weight: 800;
        color: #1B4D7E;
        line-height: 1.2;
    }
    .bp-muted {
        color: #52606D;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_juta(nilai_juta: float) -> str:
    """Memformat angka Juta Rupiah menjadi teks ringkas yang mudah dibaca."""
    if abs(nilai_juta) >= 1000:
        return f"Rp {nilai_juta / 1000:,.2f} Miliar (Rp {nilai_juta:,.1f} Juta)"
    return f"Rp {nilai_juta:,.1f} Juta"


@st.cache_data(show_spinner="Melatih 4 model regresi dan menjalankan 5-Fold Cross-Validation...")
def load_default_bundle() -> PipelineBundle:
    return train_and_evaluate_all(DEFAULT_DATASET_PATH)


def build_bundle_from_upload(uploaded_file) -> PipelineBundle:
    df_up = pd.read_csv(uploaded_file)
    return train_and_evaluate_all(df_up)


def plot_simple_linear_line(bundle: PipelineBundle) -> plt.Figure:
    """Visualisasi persamaan garis lurus y = b0 + b1 * luas_tanah."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=130)
    x_train_lt = bundle.X_train["luas_tanah"].to_numpy(dtype=float)
    x_test_lt = bundle.X_test["luas_tanah"].to_numpy(dtype=float)

    ax.scatter(
        x_train_lt,
        bundle.y_train,
        alpha=0.6,
        s=32,
        color="#64748B",
        label="Data Training (80%)",
    )
    ax.scatter(
        x_test_lt,
        bundle.y_test,
        alpha=0.85,
        s=42,
        color="#1B4D7E",
        edgecolors="white",
        linewidth=0.6,
        label="Data Testing (20%)",
    )

    x_grid = np.linspace(
        float(bundle.df_clean["luas_tanah"].min()),
        float(bundle.df_clean["luas_tanah"].max()),
        100,
    )
    b0 = bundle.simple_equation["b0"]
    b1 = bundle.simple_equation["b1"]
    y_line = b0 + b1 * x_grid
    ax.plot(
        x_grid,
        y_line,
        color="#B42334",
        linewidth=2.2,
        label=f"Garis Regresi: y = {b0:.1f} + {b1:.2f}x",
    )

    ax.set_title("Regresi Linier Sederhana (1 Fitur: Luas Tanah)", fontsize=11, fontweight="bold", color="#15202B")
    ax.set_xlabel("Luas Tanah (m²)", color="#334155")
    ax.set_ylabel("Harga Properti (Juta Rp)", color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(bundle: PipelineBundle, model_name: str) -> plt.Figure:
    """Scatter plot Actual vs Predicted pada Data Testing (Unseen 20%)."""
    res = bundle.results[model_name]
    y_true = bundle.y_test
    y_pred = res["y_test_pred"]
    tm = res["test_metrics"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    ax.scatter(
        y_true,
        y_pred,
        color="#1B4D7E",
        alpha=0.82,
        s=44,
        edgecolors="white",
        linewidth=0.6,
        label="Data Testing (Unseen 20%)",
    )
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    ax.plot([low, high], [low, high], "--", color="#B42334", linewidth=1.8, label="Garis Ideal (y = x)")

    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=10.5, fontweight="bold", color="#15202B")
    ax.set_xlabel("Harga Aktual (Juta Rp)", color="#334155")
    ax.set_ylabel("Harga Prediksi (Juta Rp)", color="#334155")
    ax.text(
        0.04,
        0.93,
        f"R² = {tm['R2']:.4f}\nRMSE = {tm['RMSE']:.1f} Jt\nMAE = {tm['MAE']:.1f} Jt",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_residuals(bundle: PipelineBundle, model_name: str) -> plt.Figure:
    """Residual plot (Aktual - Prediksi vs Prediksi) pada Data Testing."""
    res = bundle.results[model_name]
    y_pred = res["y_test_pred"]
    residuals = res["residuals_test"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    ax.scatter(
        y_pred,
        residuals,
        color="#0F766E",
        alpha=0.82,
        s=44,
        edgecolors="white",
        linewidth=0.6,
    )
    ax.axhline(0.0, color="#B42334", linestyle="--", linewidth=1.8, label="Residual = 0")
    ax.set_title(f"Residual Plot (Data Testing) — {model_name}", fontsize=10.5, fontweight="bold", color="#15202B")
    ax.set_xlabel("Harga Prediksi (Juta Rp)", color="#334155")
    ax.set_ylabel("Residual: Aktual − Prediksi (Juta Rp)", color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_overfitting_comparison(bundle: PipelineBundle) -> plt.Figure:
    """Grouped bar chart Train R² vs 5-Fold CV R² vs Test R² untuk deteksi overfitting."""
    short_names = [
        "Linier\nSederhana",
        "Linier Berganda\n(Utama)",
        "Polinomial\n(Deg 2)",
        "SVR\n(RBF)",
    ]
    train_r2 = [bundle.results[m]["train_metrics"]["R2"] for m in MODEL_ORDER]
    cv_r2 = [bundle.results[m]["cv_metrics"]["R2"] for m in MODEL_ORDER]
    test_r2 = [bundle.results[m]["test_metrics"]["R2"] for m in MODEL_ORDER]

    x = np.arange(len(MODEL_ORDER))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=130)
    b1 = ax.bar(x - width, train_r2, width, label="Training (80%)", color="#94A3B8")
    b2 = ax.bar(x, cv_r2, width, label="5-Fold CV", color="#1B4D7E")
    b3 = ax.bar(x + width, test_r2, width, label="Testing (20% Unseen)", color="#0F766E")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor R² (Koefisien Determinasi)", color="#334155")
    ax.set_title("Deteksi Overfitting: Perbandingan Train vs 5-Fold CV vs Test R²", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_kfold_scores(bundle: PipelineBundle, model_name: str) -> plt.Figure:
    """Visualisasi R² per Fold pada 5-Fold Cross-Validation."""
    cv_m = bundle.results[model_name]["cv_metrics"]
    folds = [f"Fold {i}" for i in range(1, len(cv_m["fold_r2"]) + 1)]
    scores = cv_m["fold_r2"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    bars = ax.bar(folds, scores, color="#1B4D7E", width=0.52)
    ax.axhline(
        cv_m["R2"],
        color="#B42334",
        linestyle="--",
        linewidth=1.8,
        label=f"Rata-rata CV R² = {cv_m['R2']:.4f} (±{cv_m['R2_std']:.4f})",
    )
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(0.02, val + 0.015),
            f"{val:.3f}",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylim(min(0.0, min(scores) - 0.05), 1.08)
    ax.set_ylabel("Skor R²", color="#334155")
    ax.set_title(f"Stabilisasi 5-Fold Cross-Validation — {model_name}", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_multiple_coefficients(bundle: PipelineBundle) -> plt.Figure:
    """Grafik koefisien Regresi Linier Berganda (Juta Rp per unit asli / kategori)."""
    coef_df = bundle.multiple_equation["coef_df"].copy()
    coef_df = coef_df.sort_values("Koefisien (b_i, Juta Rp)", ascending=True)
    colors = ["#1B4D7E" if v >= 0 else "#B42334" for v in coef_df["Koefisien (b_i, Juta Rp)"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=130)
    ax.barh(coef_df["Fitur"], coef_df["Koefisien (b_i, Juta Rp)"], color=colors, height=0.62)
    ax.axvline(0.0, color="#334155", linewidth=1.1)
    ax.set_xlabel("Koefisien b_i (Juta Rp per 1 unit fitur / selisih terhadap kecamatan referensi)")
    ax.set_title(
        f"Koefisien Regresi Linier Berganda (Referensi Kecamatan: {bundle.multiple_equation['reference_kecamatan']})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_prediction_comparison(pred_result: dict) -> plt.Figure:
    """Grafik batang perbandingan prediksi harga ke-4 model untuk input pengguna."""
    names = list(pred_result["all_predictions_juta"].keys())
    vals = [pred_result["all_predictions_juta"][n] for n in names]
    colors = ["#1B4D7E" if n == PRIMARY_MODEL_NAME else "#64748B" for n in names]

    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=130)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color=colors, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Estimasi Harga (Juta Rp)")
    ax.set_title("Perbandingan Prediksi 4 Model Regresi pada Input yang Sama", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_v = max(vals) if vals else 1.0
    ax.set_xlim(0, max_v * 1.22)
    for bar, val in zip(bars, vals):
        ax.text(
            val + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"Rp {val:,.1f} Jt",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#15202B",
        )
    fig.tight_layout()
    return fig


def plot_eda_kecamatan(df: pd.DataFrame) -> plt.Figure:
    """Grafik rata-rata harga properti per kecamatan di Bandung."""
    kec_avg = df.groupby("kecamatan")[TARGET_COL].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=130)
    bars = ax.barh(kec_avg.index, kec_avg.values, color="#1B4D7E", height=0.62)
    for bar, val in zip(bars, kec_avg.values):
        ax.text(
            val + kec_avg.max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f} Jt",
            va="center",
            fontsize=8.3,
        )
    ax.set_xlim(0, kec_avg.max() * 1.18)
    ax.set_xlabel("Rata-rata Harga (Juta Rp)")
    ax.set_title("Rata-rata Harga Properti per Kecamatan di Bandung", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_eda_histogram(df: pd.DataFrame) -> plt.Figure:
    """Histogram distribusi harga_juta."""
    fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=130)
    ax.hist(df[TARGET_COL], bins=16, color="#0F766E", edgecolor="white", alpha=0.88)
    ax.axvline(df[TARGET_COL].mean(), color="#B42334", linestyle="--", linewidth=1.6, label=f"Mean: {df[TARGET_COL].mean():,.0f} Jt")
    ax.axvline(df[TARGET_COL].median(), color="#D97706", linestyle=":", linewidth=1.8, label=f"Median: {df[TARGET_COL].median():,.0f} Jt")
    ax.set_xlabel("Harga Properti (Juta Rp)")
    ax.set_ylabel("Jumlah Sampel")
    ax.set_title("Distribusi Target Harga Properti Bandung", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap matriks korelasi Pearson fitur numerik dan harga_juta (murni Matplotlib)."""
    cols = NUMERIC_FEATURES + [TARGET_COL]
    labels = ["Luas Tanah", "Luas Bangunan", "Kamar Tidur", "Kamar Mandi", "Harga (Juta)"]
    corr = df[cols].corr().fillna(0.0).to_numpy()

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
    im = ax.imshow(corr, cmap="Blues", vmin=-0.2, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax.set_yticklabels(labels, fontsize=8.8)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            txt_color = "white" if val > 0.55 else "#15202B"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Korelasi Pearson (r)")
    ax.set_title("Matriks Korelasi Fitur Numerik & Harga", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return fig


def main() -> None:
    # Sidebar: Kontrol Dataset & Ringkasan Akademik
    with st.sidebar:
        st.title("BumiPrice")
        st.caption("Prediksi Harga Tanah & Rumah Bandung\n100% Python • Streamlit • Scikit-Learn")
        st.divider()

        st.subheader("Sumber Dataset")
        uploaded = st.file_uploader(
            "Ganti dengan CSV asli (opsional)",
            type=["csv"],
            help="Kolom wajib: kecamatan, luas_tanah, luas_bangunan, kamar_tidur, kamar_mandi, harga_juta",
        )
        if uploaded is not None:
            try:
                bundle = build_bundle_from_upload(uploaded)
                st.success(f"Dataset kustom aktif ({bundle.audit['clean_rows']} baris).")
            except Exception as exc:
                st.error(f"Gagal memuat CSV: {exc}")
                bundle = load_default_bundle()
        else:
            bundle = load_default_bundle()
            st.info(f"Dataset default aktif:\n`data/bandung_property.csv` ({bundle.audit['clean_rows']} baris)")

        st.divider()
        st.subheader("Konfigurasi Kuliah")
        st.markdown(
            """
            - **Model Utama:** Regresi Linier Berganda
            - **Pembanding:** Linier Sederhana, Polinomial (Deg 2), SVR (RBF)
            - **Split Data:** 80% Training / 20% Testing
            - **Validasi:** 5-Fold Cross-Validation
            - **Metrik:** MSE, RMSE, MAE, R²
            """
        )

    # Header Utama
    primary_test = bundle.results[PRIMARY_MODEL_NAME]["test_metrics"]
    st.markdown(
        f"""
        <div class="bp-header">
            <h1>BumiPrice — Prediksi Harga Tanah &amp; Rumah di Bandung</h1>
            <p>
                Tugas Besar Pengenalan Pola Berbasis Pembelajaran Mesin •
                Model Utama: <strong>{PRIMARY_MODEL_NAME}</strong>
                (Test R² = <strong>{primary_test['R2']:.4f}</strong>,
                Test RMSE = <strong>Rp {primary_test['RMSE']:,.1f} Juta</strong>)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_pred, tab_eval, tab_eda = st.tabs(
        [
            "1. Prediksi Harga Properti",
            "2. Evaluasi Model & Deteksi Overfitting",
            "3. Eksplorasi Dataset & Rumus Kuliah",
        ]
    )

    # =========================================================================
    # TAB 1: PREDIKSI HARGA PROPERTI
    # =========================================================================
    with tab_pred:
        st.subheader("Simulasi Prediksi Harga Properti Bandung")
        st.write(
            "Masukkan karakteristik tanah atau rumah di bawah ini. Model utama (**Regresi Linier Berganda**) "
            "akan menghitung taksiran harga beserta perbandingan langsung terhadap 3 algoritma regresi lainnya."
        )

        # Preset simulasi cepat agar mudah didemokan saat presentasi
        preset_col1, preset_col2, preset_col3, _ = st.columns([1.2, 1.3, 1.3, 2.2])
        if preset_col1.button("Preset: Rumah Dago", width="stretch"):
            st.session_state["preset"] = ("Dago", 200, 180, 4, 3, False)
        if preset_col2.button("Preset: Rumah Antapani", width="stretch"):
            st.session_state["preset"] = ("Antapani", 120, 95, 3, 2, False)
        if preset_col3.button("Preset: Tanah Bojongsoang", width="stretch"):
            st.session_state["preset"] = ("Bojongsoang", 180, 0, 0, 0, True)

        default_kec = "Dago" if "Dago" in bundle.kecamatan_list else bundle.kecamatan_list[0]
        p_kec, p_lt, p_lb, p_kt, p_km, p_tanah = st.session_state.get(
            "preset", (default_kec, 150, 120, 3, 2, False)
        )
        if p_kec not in bundle.kecamatan_list:
            p_kec = bundle.kecamatan_list[0]

        col_form, col_result = st.columns([5, 7], gap="large")

        with col_form:
            tanah_kosong = st.checkbox(
                "Properti berupa Tanah Kosong (luas bangunan & kamar = 0)",
                value=p_tanah,
            )

            kecamatan = st.selectbox(
                "Kecamatan di Bandung",
                options=bundle.kecamatan_list,
                index=bundle.kecamatan_list.index(p_kec),
            )
            luas_tanah = st.number_input(
                "Luas Tanah (m²)",
                min_value=20,
                max_value=5000,
                value=int(p_lt),
                step=10,
            )

            if tanah_kosong:
                luas_bangunan = 0
                kamar_tidur = 0
                kamar_mandi = 0
                st.caption("Mode tanah kosong aktif: `luas_bangunan = 0`, `kamar_tidur = 0`, `kamar_mandi = 0`.")
            else:
                luas_bangunan = st.number_input(
                    "Luas Bangunan (m²)",
                    min_value=18,
                    max_value=3000,
                    value=max(18, int(p_lb)),
                    step=10,
                )
                c_kt, c_km = st.columns(2)
                kamar_tidur = c_kt.number_input(
                    "Kamar Tidur",
                    min_value=1,
                    max_value=15,
                    value=max(1, int(p_kt)),
                    step=1,
                )
                kamar_mandi = c_km.number_input(
                    "Kamar Mandi",
                    min_value=1,
                    max_value=15,
                    value=max(1, int(p_km)),
                    step=1,
                )

            pred_res = predict_property(
                bundle=bundle,
                kecamatan=kecamatan,
                luas_tanah=float(luas_tanah),
                luas_bangunan=float(luas_bangunan),
                kamar_tidur=int(kamar_tidur),
                kamar_mandi=int(kamar_mandi),
            )

        with col_result:
            utama_jt = pred_res["primary_prediction_juta"]
            harga_per_m2 = utama_jt / float(luas_tanah)
            kec_avg = float(bundle.df_clean.loc[bundle.df_clean["kecamatan"] == kecamatan, TARGET_COL].mean())
            selisih_pct = ((utama_jt - kec_avg) / kec_avg) * 100.0

            st.markdown(
                f"""
                <div class="bp-card">
                    <div class="bp-muted">Estimasi Harga — Model Utama ({PRIMARY_MODEL_NAME})</div>
                    <div class="bp-price-big">{format_juta(utama_jt)}</div>
                    <div class="bp-muted" style="margin-top:0.45rem;">
                        Harga efektif per m² tanah: <strong>Rp {harga_per_m2:,.2f} Juta/m²</strong> •
                        Rata-rata {kecamatan}: <strong>Rp {kec_avg:,.1f} Juta</strong> ({selisih_pct:+.1f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_comp = plot_prediction_comparison(pred_res)
            st.pyplot(fig_comp)
            plt.close(fig_comp)

            with st.expander("Lihat Rincian Perhitungan Persamaan Regresi Linier Berganda (y = b₀ + Σ bᵢxᵢ)", expanded=True):
                st.dataframe(
                    pred_res["multiple_breakdown_df"],
                    width="stretch",
                    hide_index=True,
                )
                total_exact = float(pred_res["multiple_breakdown_df"]["Kontribusi (Juta Rp)"].sum())
                st.caption(
                    f"Penjumlahan eksak persamaan linier: **Rp {total_exact:,.2f} Juta** "
                    f"(batas minimum taksiran wajar: Rp 50 Juta)."
                )

    # =========================================================================
    # TAB 2: EVALUASI MODEL & DETEKSI OVERFITTING
    # =========================================================================
    with tab_eval:
        st.subheader("Perbandingan 4 Algoritma Regresi (Split 80:20 & 5-Fold Cross-Validation)")
        st.dataframe(bundle.comparison_df, width="stretch", hide_index=True)

        selected_model = st.selectbox(
            "Pilih model untuk melihat detail 4 metrik wajib (MSE, RMSE, MAE, R²) & grafik diagnostik:",
            options=MODEL_ORDER,
            index=MODEL_ORDER.index(PRIMARY_MODEL_NAME),
        )
        m_res = bundle.results[selected_model]

        # Ringkasan 4 Metrik Wajib pada Data Testing (Unseen 20%)
        st.markdown(f"#### Metrik Evaluasi Wajib pada Data Testing (20% Unseen) — {selected_model}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MSE (Juta Rp)²", f"{m_res['test_metrics']['MSE']:,.2f}")
        k2.metric("RMSE (Juta Rp)", f"{m_res['test_metrics']['RMSE']:,.2f}")
        k3.metric("MAE (Juta Rp)", f"{m_res['test_metrics']['MAE']:,.2f}")
        k4.metric("R-Squared (R²)", f"{m_res['test_metrics']['R2']:.4f}")

        # Tabel Perbandingan Training vs 5-Fold CV vs Testing untuk Deteksi Overfitting
        st.markdown("#### Deteksi Overfitting: Training (80%) vs 5-Fold Cross-Validation vs Testing (20%)")
        phase_df = pd.DataFrame(
            [
                {"Fase Evaluasi": "Training (80%)", **m_res["train_metrics"]},
                {
                    "Fase Evaluasi": f"5-Fold Cross-Validation (±R² std: {m_res['cv_metrics']['R2_std']:.4f})",
                    "MSE": m_res["cv_metrics"]["MSE"],
                    "RMSE": m_res["cv_metrics"]["RMSE"],
                    "MAE": m_res["cv_metrics"]["MAE"],
                    "R2": m_res["cv_metrics"]["R2"],
                },
                {"Fase Evaluasi": "Testing / Unseen Data (20%)", **m_res["test_metrics"]},
            ]
        )
        c_phase, c_status = st.columns([7, 5])
        with c_phase:
            st.dataframe(phase_df, width="stretch", hide_index=True)
        with c_status:
            st.info(
                f"**Status Generalisasi:** {m_res['fit_status']}\n\n"
                f"- Selisih Train R² − CV R²: `{m_res['gap_train_cv_r2']:+.4f}`\n"
                f"- Selisih Train R² − Test R²: `{m_res['gap_train_test_r2']:+.4f}`\n\n"
                "Model dikatakan *Good Fit* bila skor Training, 5-Fold CV, dan Testing tinggi serta konsisten (selisih kecil)."
            )

        # Grafik Overfitting & Stabilitas K-Fold
        g1, g2 = st.columns([6, 6])
        with g1:
            fig_ov = plot_overfitting_comparison(bundle)
            st.pyplot(fig_ov)
            plt.close(fig_ov)
        with g2:
            fig_kf = plot_kfold_scores(bundle, selected_model)
            st.pyplot(fig_kf)
            plt.close(fig_kf)

        # Grafik Actual vs Predicted & Residual Plot
        st.markdown("#### Diagnostik Akurasi Prediksi & Residual (Data Testing)")
        d1, d2 = st.columns(2)
        with d1:
            fig_avp = plot_actual_vs_predicted(bundle, selected_model)
            st.pyplot(fig_avp)
            plt.close(fig_avp)
        with d2:
            fig_res = plot_residuals(bundle, selected_model)
            st.pyplot(fig_res)
            plt.close(fig_res)

        st.divider()

        # Visualisasi Persamaan Regresi Linier Sederhana & Koefisien Regresi Linier Berganda
        st.markdown("#### Transparansi Persamaan Model Linier (Materi Inti Kelas)")
        eq1, eq2 = st.columns([5.5, 6.5])
        with eq1:
            st.markdown("**1. Regresi Linier Sederhana (1 Fitur: `luas_tanah`)**")
            st.latex(bundle.simple_equation["formula_latex"])
            st.caption(
                f"Intercept b₀ = {bundle.simple_equation['b0']:.2f} Juta Rp • "
                f"Slope b₁ = {bundle.simple_equation['b1']:.2f} Juta Rp per m² luas tanah."
            )
            fig_simple = plot_simple_linear_line(bundle)
            st.pyplot(fig_simple)
            plt.close(fig_simple)

        with eq2:
            st.markdown("**2. Regresi Linier Berganda — Model Utama (Seluruh Fitur)**")
            st.latex(r"\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n")
            st.caption(
                f"Intercept b₀ = {bundle.multiple_equation['b0']:.2f} Juta Rp "
                f"(Kecamatan referensi One-Hot Encoding: **{bundle.multiple_equation['reference_kecamatan']}**)."
            )
            fig_coef = plot_multiple_coefficients(bundle)
            st.pyplot(fig_coef)
            plt.close(fig_coef)

        with st.expander("Lihat Tabel Lengkap Koefisien Regresi Linier Berganda (b_i)"):
            st.dataframe(
                bundle.multiple_equation["coef_df"][["Fitur", "Koefisien (b_i, Juta Rp)", "Arah Pengaruh"]],
                width="stretch",
                hide_index=True,
            )

    # =========================================================================
    # TAB 3: EKSPLORASI DATASET & RUMUS KULIAH
    # =========================================================================
    with tab_eda:
        st.subheader("Audit & Eksplorasi Dataset Properti Bandung")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Sampel Bersih", f"{bundle.audit['clean_rows']} baris")
        m2.metric("Training / Testing", f"{len(bundle.X_train)} / {len(bundle.X_test)} (80:20)")
        m3.metric("Rumah / Tanah Kosong", f"{bundle.audit['rumah_rows']} / {bundle.audit['tanah_kosong_rows']}")
        m4.metric("Rata-rata Harga", f"Rp {bundle.df_clean[TARGET_COL].mean():,.1f} Jt")

        e1, e2 = st.columns(2)
        with e1:
            fig_kec = plot_eda_kecamatan(bundle.df_clean)
            st.pyplot(fig_kec)
            plt.close(fig_kec)
        with e2:
            fig_hist = plot_eda_histogram(bundle.df_clean)
            st.pyplot(fig_hist)
            plt.close(fig_hist)

        c_heat, c_table = st.columns([6, 6])
        with c_heat:
            fig_corr = plot_correlation_heatmap(bundle.df_clean)
            st.pyplot(fig_corr)
            plt.close(fig_corr)
        with c_table:
            st.markdown("**Ringkasan Statistik per Kecamatan (Juta Rp)**")
            kec_summary = (
                bundle.df_clean.groupby("kecamatan")[TARGET_COL]
                .agg(Jumlah="count", Minimum="min", Median="median", Rata_Rata="mean", Maksimum="max")
                .sort_values("Rata_Rata", ascending=False)
                .round(1)
                .reset_index()
            )
            st.dataframe(kec_summary, width="stretch", hide_index=True)

        with st.expander("Pratinjau Data Mentah (`data/bandung_property.csv`)"):
            st.dataframe(bundle.df_clean, width="stretch", hide_index=True)
            csv_bytes = bundle.df_clean.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Dataset CSV",
                data=csv_bytes,
                file_name="bandung_property.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Ringkasan Rumus Matematis (Materi Pengenalan Pola)")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**4 Algoritma Regresi**")
            st.markdown("1. **Regresi Linier Sederhana:**")
            st.latex(r"\hat{y} = b_0 + b_1 x")
            st.markdown("2. **Regresi Linier Berganda (Model Utama):**")
            st.latex(r"\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n")
            st.markdown("3. **Regresi Polinomial (Derajat 2):**")
            st.latex(r"\hat{y} = b_0 + \sum_{j=1}^{p} b_j x_j + \sum_{j=1}^{p} b_{jj} x_j^2 + \sum_{j<k} b_{jk} x_j x_k")
            st.markdown("4. **Support Vector Regression (Kernel RBF):**")
            st.latex(r"K(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)")

        with r2:
            st.markdown("**4 Metrik Evaluasi Wajib**")
            st.markdown("1. **Mean Squared Error (MSE):**")
            st.latex(r"\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2")
            st.markdown("2. **Root Mean Squared Error (RMSE):**")
            st.latex(r"\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}")
            st.markdown("3. **Mean Absolute Error (MAE):**")
            st.latex(r"\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|")
            st.markdown("4. **Koefisien Determinasi ($R^2$):**")
            st.latex(r"R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}")


if __name__ == "__main__":
    main()
