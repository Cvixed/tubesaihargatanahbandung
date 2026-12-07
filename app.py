"""BumiPrice Long-Horizon — Website Interaktif Prediksi Pola & Proyeksi Harga Tanah Bandung.

Tugas Besar Kecerdasan Buatan (Pengenalan Pola berbasis Pembelajaran Mesin — Regresi).
Menggunakan 4 model Regresi murni (Log-Linear Makro, Linier Sederhana, Linier Berganda OLS,
dan Polinomial Degree 2) untuk membandingkan harga tanah saat beli vs puluhan hingga
ratusan tahun ke depan beserta faktor inflasi dan makroekonomi.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from land_forecast_pipeline import (
    DEFAULT_DATASET_PATH,
    MIN_TUBES_SAMPLES,
    MODEL_LOG_LINEAR,
    MODEL_MULTIPLE_LINEAR,
    MODEL_ORDER,
    MODEL_POLY,
    MODEL_SIMPLE_LINEAR,
    LandForecastBundle,
    project_land_horizon,
    train_and_evaluate_models,
)
from run_forecast import format_rupiah_juta


st.set_page_config(
    page_title="BumiPrice — Proyeksi Harga Tanah Jangka Panjang",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .bp-header {
        border-top: 4px solid #1B4D7E;
        background-color: #FFFFFF;
        border-left: 1px solid #DCE3EC;
        border-right: 1px solid #DCE3EC;
        border-bottom: 1px solid #DCE3EC;
        border-radius: 6px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .bp-header h1 {
        margin: 0;
        font-size: 1.6rem;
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
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .bp-big {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1B4D7E;
        line-height: 1.25;
    }
    .bp-muted {
        color: #52606D;
        font-size: 0.87rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Melatih 4 model Regresi pada dataset historis...")
def get_default_bundle() -> LandForecastBundle:
    return train_and_evaluate_models(DEFAULT_DATASET_PATH)


def load_bundle_from_upload(uploaded_file) -> LandForecastBundle:
    df_up = pd.read_csv(uploaded_file)
    return train_and_evaluate_models(df_up)


def render_header(bundle: LandForecastBundle) -> None:
    audit = bundle.audit
    badge = (
        f"MEMENUHI syarat ≥ {MIN_TUBES_SAMPLES} sampel ({audit['clean_rows']} baris)"
        if audit["meets_min_100_samples"]
        else f"PERINGATAN: {audit['clean_rows']} baris (< {MIN_TUBES_SAMPLES} sampel)"
    )
    st.markdown(
        f"""
        <div class="bp-header">
            <h1>BumiPrice Long-Horizon — Prediksi Pola & Proyeksi Harga Tanah Bandung</h1>
            <p>
                Tugas Besar Kecerdasan Buatan (Pengenalan Pola — Regresi) |
                Dataset: <b>{audit['year_min']}–{audit['year_max']}</b> ({audit['kecamatan_count']} kecamatan) |
                Status Data: <b>{badge}</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    with st.sidebar:
        st.header("Sumber Dataset")
        uploaded = st.file_uploader(
            "Upload CSV Historis Baru (Opsional)",
            type=["csv"],
            help="Minimal memiliki kolom: tahun, kecamatan, harga_per_m2_juta (opsional: inflasi_persen, bi_rate_persen, dll.)",
        )
        if uploaded is not None:
            try:
                bundle = load_bundle_from_upload(uploaded)
                st.success(f"Dataset kustom dimuat ({bundle.audit['clean_rows']} baris).")
            except Exception as exc:
                st.error(f"Gagal memuat CSV: {exc}")
                bundle = get_default_bundle()
        else:
            bundle = get_default_bundle()
            st.info(
                f"Menggunakan dataset default terverifikasi ({bundle.audit['clean_rows']} sampel, "
                f"{bundle.audit['year_min']}–{bundle.audit['year_max']})."
            )

        st.markdown("---")
        st.subheader("Ringkasan Akurasi Model Utama")
        res_main = bundle.results[MODEL_LOG_LINEAR]
        st.metric("Unseen Test R²", f"{res_main['test_metrics']['R2']:.4f}")
        st.metric("5-Fold CV R²", f"{res_main['cv_metrics']['cv_r2_mean']:.4f}")
        st.metric("Test RMSE", f"Rp {res_main['test_metrics']['RMSE']:.2f} Jt/m²")

    render_header(bundle)

    tab1, tab2, tab3 = st.tabs(
        [
            "📈 Simulasi Beli vs Masa Depan",
            "🧪 Validasi & Evaluasi Model Regresi",
            "📊 Eksplorasi Dataset & Rumus Teori",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: SIMULASI BELI SEKARANG VS PULUHAN / RATUSAN TAHUN KE DEPAN
    # ------------------------------------------------------------------
    with tab1:
        col_in, col_out = st.columns([1.05, 1.95], gap="large")

        with col_in:
            st.subheader("Parameter Pembelian & Makro")
            kecamatan = st.selectbox("Pilih Kecamatan di Bandung", bundle.kecamatan_list, index=bundle.kecamatan_list.index("Dago") if "Dago" in bundle.kecamatan_list else 0)
            luas_m2 = st.number_input("Luas Tanah (m²)", min_value=10.0, max_value=50000.0, value=200.0, step=10.0)
            buy_year = st.number_input("Tahun Pembelian", min_value=2020, max_value=2100, value=2026, step=1)

            preview = project_land_horizon(bundle, kecamatan, luas_m2, int(buy_year), horizons=[0])
            fair_m2 = float(preview["model_fair_price_m2_juta"])

            use_custom_price = st.checkbox("Input Harga Tawaran Penjual Manual?", value=False)
            if use_custom_price:
                custom_buy_m2 = st.number_input(
                    "Harga Beli Aktual per m² (Juta Rp)",
                    min_value=0.1,
                    max_value=500.0,
                    value=fair_m2,
                    step=0.25,
                )
            else:
                custom_buy_m2 = None
                st.caption(f"Menggunakan estimasi wajar model tahun {int(buy_year)}: **Rp {fair_m2:,.2f} Juta/m²**")

            horizon_choices = [1, 3, 5, 10, 15, 20, 25, 30, 50, 75, 100, 150, 200]
            selected_horizons = st.multiselect(
                "Horizon Proyeksi (+Tahun ke Depan)",
                options=horizon_choices,
                default=[5, 10, 25, 50, 100],
            )
            if not selected_horizons:
                selected_horizons = [5, 10, 25, 50, 100]

            kec_macro = bundle.kecamatan_macro_defaults.get(kecamatan, bundle.macro_defaults)
            with st.expander("Asumsi Faktor Makroekonomi Masa Depan", expanded=True):
                inflasi_pct = st.slider("Rata-rata Inflasi Tahunan (%/thn)", 0.5, 12.0, 3.5, 0.1)
                bi_rate_pct = st.slider("Rata-rata BI-Rate (%)", 1.0, 12.0, float(kec_macro["bi_rate_persen"]), 0.25)
                pdrb_pct = st.slider("Pertumbuhan PDRB Bandung (%/thn)", -2.0, 10.0, float(kec_macro["pertumbuhan_pdrb_persen"]), 0.1)
                pop_pct = st.slider("Pertumbuhan Penduduk (%/thn)", -1.0, 4.0, float(kec_macro["pertumbuhan_penduduk_persen"]), 0.05)
                infra_score = st.slider("Indeks Infrastruktur Wilayah (1–10)", 1.0, 10.0, float(kec_macro["indeks_infrastruktur"]), 0.1)

        macro_overrides = {
            "inflasi_persen": inflasi_pct,
            "bi_rate_persen": bi_rate_pct,
            "pertumbuhan_pdrb_persen": pdrb_pct,
            "pertumbuhan_penduduk_persen": pop_pct,
            "indeks_infrastruktur": infra_score,
        }

        proj = project_land_horizon(
            bundle=bundle,
            kecamatan=kecamatan,
            luas_tanah_m2=luas_m2,
            buy_year=int(buy_year),
            horizons=selected_horizons,
            custom_buy_price_per_m2_juta=custom_buy_m2,
            macro_overrides=macro_overrides,
        )
        proj_df: pd.DataFrame = proj["projection_df"]
        comp_df: pd.DataFrame = proj["model_comparison_df"]

        with col_out:
            last_row = proj_df.iloc[-1]
            h_max = int(last_row["Horizon (+Tahun)"])
            y_max = int(last_row["Tahun"])

            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f"""
                    <div class="bp-card">
                        <div class="bp-muted">Modal Beli Tahun {int(buy_year)} ({luas_m2:,.0f} m²)</div>
                        <div class="bp-big">{format_rupiah_juta(float(proj['buy_total_juta']))}</div>
                        <div class="bp-muted">Rp {proj['buy_price_m2_juta']:,.2f} Juta / m²</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f"""
                    <div class="bp-card">
                        <div class="bp-muted">Estimasi Nominal Tahun {y_max} (+{h_max} thn)</div>
                        <div class="bp-big">{format_rupiah_juta(float(last_row['Total Nilai Nominal (Jt Rp)']))}</div>
                        <div class="bp-muted">Naik <b>{last_row['Kelipatan Nominal (x)']:,.2f}x</b> | CAGR {last_row['CAGR Nominal (%/thn)']:.2f}%/thn</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"""
                    <div class="bp-card">
                        <div class="bp-muted">Daya Beli Riil Setara {int(buy_year)}</div>
                        <div class="bp-big">{format_rupiah_juta(float(last_row['Total Nilai Riil Daya Beli Kini (Jt Rp)']))}</div>
                        <div class="bp-muted">Naik Riil <b>{last_row['Kelipatan Riil (x)']:,.2f}x</b> (setelah inflasi {inflasi_pct:.1f}%/thn)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Grafik interaktif 2-panel
            hist_df = bundle.df_clean[bundle.df_clean["kecamatan"] == kecamatan].sort_values("tahun")
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

            ax1 = axes[0]
            ax1.plot(hist_df["tahun"], hist_df["harga_per_m2_juta"] * luas_m2, "o-", color="#1B4D7E", linewidth=2, markersize=4, label="Historis")
            ax1.plot(proj_df["Tahun"], proj_df["Total Nilai Nominal (Jt Rp)"], "o-", color="#D9534F", linewidth=2.3, markersize=5, label="Proyeksi Nominal")
            ax1.plot(proj_df["Tahun"], proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"], "--s", color="#2E8B57", linewidth=2, markersize=4, label="Nilai Riil")
            ax1.fill_between(
                proj_df["Tahun"],
                proj_df["Skenario Konservatif Total (Jt Rp)"],
                proj_df["Skenario Optimis Total (Jt Rp)"],
                color="#D9534F",
                alpha=0.14,
                label="Skenario Konservatif–Optimis",
            )
            ax1.set_yscale("log")
            ax1.set_title(f"Tren & Proyeksi {kecamatan} ({luas_m2:.0f} m²)", fontsize=10.5, fontweight="bold")
            ax1.set_xlabel("Tahun")
            ax1.set_ylabel("Total Nilai (Juta Rp — Skala Log)")
            ax1.grid(True, which="both", linestyle=":", alpha=0.5)
            ax1.legend(fontsize=8)

            ax2 = axes[1]
            styles = {
                MODEL_LOG_LINEAR: ("#D9534F", "-", 2.3),
                MODEL_MULTIPLE_LINEAR: ("#1B4D7E", "--", 2.0),
                MODEL_POLY: ("#E67E22", "-.", 2.0),
                MODEL_SIMPLE_LINEAR: ("#7F8C8D", ":", 2.1),
            }
            for m_name in MODEL_ORDER:
                c, ls, lw = styles[m_name]
                ax2.plot(comp_df["Tahun"], np.maximum(1.0, comp_df[m_name]), linestyle=ls, linewidth=lw, marker="o", markersize=4, color=c, label=m_name)
            ax2.set_yscale("log")
            ax2.set_title("Perbandingan Ekstrapolasi 4 Model Regresi", fontsize=10.5, fontweight="bold")
            ax2.set_xlabel("Tahun")
            ax2.set_ylabel("Prediksi Total (Juta Rp — Skala Log)")
            ax2.grid(True, which="both", linestyle=":", alpha=0.5)
            ax2.legend(fontsize=7.8)

            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.subheader("Tabel Perbandingan Tahun Beli vs Masa Depan")
            display_tbl = pd.DataFrame(
                {
                    "Horizon": [f"+{h} thn" if h > 0 else "Beli (0)" for h in proj_df["Horizon (+Tahun)"]],
                    "Tahun": proj_df["Tahun"],
                    "Harga/m² Nominal": [format_rupiah_juta(v) for v in proj_df["Harga/m² Nominal (Jt Rp)"]],
                    "Total Nominal": [format_rupiah_juta(v) for v in proj_df["Total Nilai Nominal (Jt Rp)"]],
                    f"Daya Beli Setara {int(buy_year)}": [format_rupiah_juta(v) for v in proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"]],
                    "Naik (Nom)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Nominal (x)"]],
                    "Naik (Riil)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Riil (x)"]],
                    "CAGR Nominal": [f"{v:.2f}%/thn" for v in proj_df["CAGR Nominal (%/thn)"]],
                }
            )
            st.dataframe(display_tbl, width="stretch", hide_index=True)

            st.download_button(
                "Unduh Tabel Proyeksi (CSV)",
                data=proj_df.to_csv(index=False).encode("utf-8"),
                file_name=f"proyeksi_{kecamatan.lower().replace(' ', '_')}_{int(buy_year)}.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 2: VALIDASI & EVALUASI 4 MODEL REGRESI
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Perbandingan 4 Model Regresi (Split Kronologis + 5-Fold CV)")
        st.caption(
            f"Data Training: {len(bundle.train_df)} baris ({bundle.train_df['tahun'].min()}–{bundle.train_df['tahun'].max()}) | "
            f"Data Testing (Unseen Future Years): {len(bundle.test_df)} baris ({bundle.test_df['tahun'].min()}–{bundle.test_df['tahun'].max()})"
        )
        st.dataframe(bundle.comparison_df, width="stretch", hide_index=True)

        y_true = bundle.test_df["harga_per_m2_juta"].to_numpy()
        y_pred = bundle.results[MODEL_LOG_LINEAR]["y_test_pred"]
        residuals = y_true - y_pred

        fig_val, axes_v = plt.subplots(1, 3, figsize=(15, 4.4))
        short_names = ["Log-Linear\n(Utama)", "Linier\nSederhana", "Linier\nBerganda", "Polinomial\n(Deg 2)"]
        x = np.arange(len(MODEL_ORDER))
        w = 0.25
        cv_col = [c for c in bundle.comparison_df.columns if "CV R2" in c][0]

        axes_v[0].bar(x - w, bundle.comparison_df["Train R2"], w, label="Train R²", color="#1B4D7E")
        axes_v[0].bar(x, bundle.comparison_df[cv_col], w, label="5-Fold CV R²", color="#2E8B57")
        axes_v[0].bar(x + w, bundle.comparison_df["Test R2"], w, label="Unseen Test R²", color="#D9534F")
        axes_v[0].axhline(0.0, color="#52606D", linewidth=0.9)
        axes_v[0].set_xticks(x)
        axes_v[0].set_xticklabels(short_names, fontsize=8.5)
        axes_v[0].set_ylim(-0.15, 1.25)
        axes_v[0].set_title("Evaluasi R² & Generalisasi", fontweight="bold")
        axes_v[0].grid(axis="y", linestyle=":", alpha=0.5)
        axes_v[0].legend(fontsize=7.5, loc="upper right", ncol=2)

        min_v = float(min(y_true.min(), y_pred.min())) * 0.9
        max_v = float(max(y_true.max(), y_pred.max())) * 1.05
        axes_v[1].scatter(y_true, y_pred, color="#1B4D7E", alpha=0.85, edgecolor="white", s=50)
        axes_v[1].plot([min_v, max_v], [min_v, max_v], "--", color="#D9534F", linewidth=1.6, label="Ideal (y = ŷ)")
        axes_v[1].set_title("Actual vs Predicted (Unseen Test)", fontweight="bold")
        axes_v[1].set_xlabel("Aktual (Jt/m²)")
        axes_v[1].set_ylabel("Prediksi (Jt/m²)")
        axes_v[1].grid(True, linestyle=":", alpha=0.5)
        axes_v[1].legend(fontsize=8)

        axes_v[2].scatter(y_pred, residuals, color="#2E8B57", alpha=0.85, edgecolor="white", s=50)
        axes_v[2].axhline(0.0, color="#D9534F", linestyle="--", linewidth=1.6)
        axes_v[2].set_title("Residual Plot Model Utama", fontweight="bold")
        axes_v[2].set_xlabel("Prediksi (Jt/m²)")
        axes_v[2].set_ylabel("Residual (Aktual − Prediksi)")
        axes_v[2].grid(True, linestyle=":", alpha=0.5)

        plt.tight_layout()
        st.pyplot(fig_val, width="stretch")
        plt.close(fig_val)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("CAGR Riil Historis per Kecamatan")
            cagr_df = pd.DataFrame(
                [{"Kecamatan": k, "CAGR Riil (%/thn)": v} for k, v in sorted(bundle.kecamatan_real_cagr.items(), key=lambda kv: kv[1], reverse=True)]
            )
            st.dataframe(cagr_df, width="stretch", hide_index=True)
        with c2:
            st.subheader("Bobot Faktor Makroekonomi")
            st.dataframe(bundle.factor_coefficients_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: EKSPLORASI DATASET & RUMUS TEORI
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Audit & Eksplorasi Dataset Historis")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Jumlah Sampel Bersih", bundle.audit["clean_rows"])
        a2.metric("Rentang Tahun", f"{bundle.audit['year_min']}–{bundle.audit['year_max']}")
        a3.metric("Jumlah Kecamatan", bundle.audit["kecamatan_count"])
        a4.metric("Baris Dibuang", bundle.audit["dropped_invalid_rows"])

        pivot_df = bundle.df_clean.pivot(index="tahun", columns="kecamatan", values="harga_per_m2_juta")
        fig_hist, ax_h = plt.subplots(figsize=(12, 4.5))
        for col in pivot_df.columns:
            ax_h.plot(pivot_df.index, pivot_df[col], marker="o", markersize=3.5, linewidth=1.7, label=col)
        ax_h.set_title("Pergerakan Harga Tanah Historis per Kecamatan (Juta Rp / m²)", fontweight="bold")
        ax_h.set_xlabel("Tahun")
        ax_h.set_ylabel("Harga per m² (Juta Rp)")
        ax_h.grid(True, linestyle=":", alpha=0.5)
        ax_h.legend(ncol=5, fontsize=8, loc="upper left")
        plt.tight_layout()
        st.pyplot(fig_hist, width="stretch")
        plt.close(fig_hist)

        with st.expander("Lihat Data Mentah Lengkap & Unduh CSV"):
            st.dataframe(bundle.df_clean, width="stretch", hide_index=True)
            st.download_button(
                "Unduh Dataset Bersih (CSV)",
                data=bundle.df_clean.to_csv(index=False).encode("utf-8"),
                file_name="bandung_land_historical_clean.csv",
                mime="text/csv",
            )

        st.subheader("Landasan Matematis Model")
        st.latex(r"I_t = \prod_{\tau = t_0 + 1}^{t} \left(1 + \frac{\pi_\tau}{100}\right), \qquad P^{\text{riil}}_t = \frac{P^{\text{nominal}}_t}{I_t}")
        st.latex(r"\ln\left(\hat{P}^{\text{riil}}_{t,k}\right) = \beta_0 + \beta_k + (\gamma_0 + \gamma_k)(t - t_0) + \sum_{j} \theta_j (x_{j,t} - \bar{x}_{j,k})")
        st.latex(r"\hat{P}^{\text{nominal}}_{T_{\text{beli}} + h} = \hat{P}^{\text{riil}}_{T_{\text{beli}} + h} \times I_{T_{\text{last}}} \cdot \left(1 + \frac{\pi_{\text{asumsi}}}{100}\right)^{T_{\text{beli}} + h - T_{\text{last}}}")


if __name__ == "__main__":
    main()
