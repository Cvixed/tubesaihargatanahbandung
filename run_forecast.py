"""Script Python CLI & Interaktif untuk Pengenalan Pola dan Proyeksi Harga Tanah Jangka Panjang.

Sesuai Tugas Besar Kecerdasan Buatan (Topik: Pengenalan Pola berbasis Pembelajaran Mesin — Regresi).

Jalankan tanpa argumen untuk mode interaktif:
    python run_forecast.py

Atau jalankan langsung dengan parameter CLI:
    python run_forecast.py --kecamatan Dago --luas 200 --tahun-beli 2026 --horizon 5 10 25 50 100 --inflasi 3.5 --plot --non-interactive
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from land_forecast_pipeline import (
    DEFAULT_DATASET_PATH,
    MIN_TUBES_SAMPLES,
    MODEL_LOG_LINEAR,
    MODEL_MULTIPLE_LINEAR,
    MODEL_ORDER,
    MODEL_POLY,
    MODEL_SIMPLE_LINEAR,
    PROJECT_ROOT,
    LandForecastBundle,
    project_land_horizon,
    train_and_evaluate_models,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def format_rupiah_juta(nilai_juta: float) -> str:
    """Memformat angka dalam Juta Rupiah menjadi Juta / Miliar / Triliun / Kuadriliun."""
    abs_val = abs(nilai_juta)
    if abs_val >= 1_000_000_000:
        return f"Rp {nilai_juta / 1_000_000_000:,.2f} Kuadriliun"
    if abs_val >= 1_000_000:
        return f"Rp {nilai_juta / 1_000_000:,.2f} Triliun"
    if abs_val >= 1_000:
        return f"Rp {nilai_juta / 1_000:,.2f} Miliar"
    return f"Rp {nilai_juta:,.2f} Juta"


def _prompt_text(label: str, default: str) -> str:
    raw = input(f"{label} [default: {default}]: ").strip()
    return raw if raw else default


def _prompt_float(label: str, default: float) -> float:
    while True:
        raw = input(f"{label} [default: {default}]: ").strip().replace(",", ".")
        if not raw:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("  Input harus berupa angka. Silakan coba lagi.")


def _prompt_int(label: str, default: int) -> int:
    while True:
        raw = input(f"{label} [default: {default}]: ").strip()
        if not raw:
            return int(default)
        try:
            return int(raw)
        except ValueError:
            print("  Input harus berupa bilangan bulat. Silakan coba lagi.")


def _parse_horizons_str(raw: str) -> List[int]:
    tokens = [t.strip() for t in raw.replace(";", ",").replace(" ", ",").split(",") if t.strip()]
    horizons = sorted({int(t) for t in tokens if int(t) >= 0})
    return horizons if horizons else [0, 5, 10, 25, 50, 100]


def save_projection_plot(
    bundle: LandForecastBundle,
    projection: Dict[str, object],
    output_path: Path,
) -> Path:
    """Menyimpan grafik 2-panel: tren jangka panjang (Nominal vs Riil) & perbandingan 4 model Regresi."""
    kecamatan = str(projection["kecamatan"])
    luas = float(projection["luas_tanah_m2"])
    buy_year = int(projection["buy_year"])
    proj_df: pd.DataFrame = projection["projection_df"]  # type: ignore[assignment]
    comp_df: pd.DataFrame = projection["model_comparison_df"]  # type: ignore[assignment]

    hist_df = bundle.df_clean[bundle.df_clean["kecamatan"] == kecamatan].sort_values("tahun")
    hist_years = hist_df["tahun"].to_numpy()
    hist_total_juta = hist_df["harga_per_m2_juta"].to_numpy() * luas

    fut_years = proj_df["Tahun"].to_numpy()
    nom_total = proj_df["Total Nilai Nominal (Jt Rp)"].to_numpy()
    real_total = proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"].to_numpy()
    kons_total = proj_df["Skenario Konservatif Total (Jt Rp)"].to_numpy()
    opt_total = proj_df["Skenario Optimis Total (Jt Rp)"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    ax1 = axes[0]
    ax1.plot(hist_years, hist_total_juta, "o-", color="#1B4D7E", linewidth=2, markersize=4, label="Data Historis")
    ax1.plot(fut_years, nom_total, "o-", color="#D9534F", linewidth=2.4, markersize=5, label="Proyeksi Nominal (Log-Linear)")
    ax1.plot(fut_years, real_total, "--s", color="#2E8B57", linewidth=2, markersize=4, label="Nilai Riil (Daya Beli Tahun Beli)")
    ax1.fill_between(fut_years, kons_total, opt_total, color="#D9534F", alpha=0.14, label="Rentang Konservatif–Optimis")
    ax1.set_yscale("log")
    ax1.set_title(f"Pola & Proyeksi Nilai Tanah {kecamatan} ({luas:.0f} m²)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tahun")
    ax1.set_ylabel("Total Nilai Tanah (Juta Rp — Skala Log)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax1.annotate(
        f"Beli {buy_year}\n{format_rupiah_juta(nom_total[0])}",
        xy=(fut_years[0], nom_total[0]),
        xytext=(fut_years[0] + 4, nom_total[0] * 0.28),
        fontsize=8,
        fontweight="bold",
        color="#15202B",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#DCE3EC", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#52606D", "lw": 0.9},
    )
    if len(fut_years) > 1:
        ax1.annotate(
            f"{int(fut_years[-1])}\n{format_rupiah_juta(nom_total[-1])}",
            xy=(fut_years[-1], nom_total[-1]),
            xytext=(max(fut_years[0], fut_years[-1] - int((fut_years[-1] - fut_years[0]) * 0.34)), nom_total[-1] * 0.72),
            fontsize=8,
            fontweight="bold",
            color="#9E2A2B",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#F1C4C4", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#9E2A2B", "lw": 0.9},
        )

    ax2 = axes[1]
    styles = {
        MODEL_LOG_LINEAR: ("#D9534F", "-", 2.4),
        MODEL_MULTIPLE_LINEAR: ("#1B4D7E", "--", 2.0),
        MODEL_POLY: ("#E67E22", "-.", 2.0),
        MODEL_SIMPLE_LINEAR: ("#7F8C8D", ":", 2.2),
    }
    for m_name in MODEL_ORDER:
        color, ls, lw = styles[m_name]
        ax2.plot(
            comp_df["Tahun"].to_numpy(),
            np.maximum(1.0, comp_df[m_name].to_numpy()),
            linestyle=ls,
            linewidth=lw,
            marker="o",
            markersize=4,
            color=color,
            label=m_name,
        )
    ax2.set_yscale("log")
    ax2.set_title("Perbandingan Ekstrapolasi 4 Model Regresi", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Tahun")
    ax2.set_ylabel("Prediksi Total Nilai Tanah (Juta Rp — Skala Log)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        f"Analisis Regresi AI Proyeksi Harga Tanah Jangka Panjang | Inflasi Terkalibrasi: {projection['macro_scenario']['inflasi_persen']:.2f}%/thn",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_validation_plot(bundle: LandForecastBundle, output_path: Path) -> Path:
    """Menyimpan grafik 3-panel validasi & evaluasi model untuk laporan Tugas Besar."""
    comp = bundle.comparison_df
    y_true = bundle.test_df["harga_per_m2_juta"].to_numpy()
    y_pred_primary = bundle.results[MODEL_LOG_LINEAR]["y_test_pred"]
    residuals = y_true - y_pred_primary

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: Perbandingan R² (Train vs CV vs Unseen Test)
    ax1 = axes[0]
    short_names = ["Log-Linear\n(Utama)", "Linier\nSederhana", "Linier\nBerganda", "Polinomial\n(Deg 2)"]
    x = np.arange(len(MODEL_ORDER))
    width = 0.25
    cv_col = [c for c in comp.columns if "CV R2" in c][0]
    ax1.bar(x - width, comp["Train R2"], width, label="Train R²", color="#1B4D7E")
    ax1.bar(x, comp[cv_col], width, label="5-Fold CV R²", color="#2E8B57")
    ax1.bar(x + width, comp["Test R2"], width, label="Unseen Test R²", color="#D9534F")
    ax1.axhline(0.0, color="#52606D", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylim(-0.15, 1.25)
    ax1.set_title("Evaluasi R² & Generalisasi Model", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Skor R²")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.5, loc="upper right", ncol=2)

    # Panel 2: Actual vs Predicted (Unseen Test Years)
    ax2 = axes[1]
    min_v = float(min(y_true.min(), y_pred_primary.min())) * 0.9
    max_v = float(max(y_true.max(), y_pred_primary.max())) * 1.05
    ax2.scatter(y_true, y_pred_primary, color="#1B4D7E", alpha=0.85, edgecolor="white", s=55)
    ax2.plot([min_v, max_v], [min_v, max_v], "--", color="#D9534F", linewidth=1.8, label="Ideal (y = ŷ)")
    ax2.set_title("Actual vs Predicted (Unseen Test)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Harga Aktual (Juta Rp/m²)")
    ax2.set_ylabel("Harga Prediksi Model Utama (Juta Rp/m²)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    # Panel 3: Residual Plot (Unseen Test Years)
    ax3 = axes[2]
    ax3.scatter(y_pred_primary, residuals, color="#2E8B57", alpha=0.85, edgecolor="white", s=55)
    ax3.axhline(0.0, color="#D9534F", linestyle="--", linewidth=1.6)
    ax3.set_title("Residual Plot Model Utama", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Harga Prediksi (Juta Rp/m²)")
    ax3.set_ylabel("Residual (Aktual − Prediksi)")
    ax3.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(
        "Validasi & Evaluasi Luaran Model Regresi (Split Kronologis + 5-Fold Cross-Validation)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def print_report(bundle: LandForecastBundle, projection: Dict[str, object]) -> None:
    """Mencetak laporan lengkap pengenalan pola, metrik evaluasi Regresi, dan perbandingan beli vs masa depan."""
    audit = bundle.audit
    syarat_100 = (
        f"MEMENUHI (>= {MIN_TUBES_SAMPLES})"
        if audit["meets_min_100_samples"]
        else f"PERINGATAN (< {MIN_TUBES_SAMPLES} sampel syarat Tubes!)"
    )
    print("\n" + "=" * 96)
    print("  MODEL AI (REGRESI) PENGENALAN POLA & PROYEKSI HARGA TANAH JANGKA PANJANG")
    print("=" * 96)
    print(
        f"[1] Ringkasan Dataset: {audit['clean_rows']} baris bersih (dibuang: {audit['dropped_invalid_rows']}) "
        f"| Syarat Min. 100 Sampel: {syarat_100}"
    )
    print(
        f"    Rentang Tahun: {audit['year_min']}–{audit['year_max']} ({audit['unique_years']} tahun) "
        f"| Wilayah/Kecamatan: {audit['kecamatan_count']}"
    )
    print(
        f"    Split Kronologis: Train={len(bundle.train_df)} baris "
        f"({bundle.train_df['tahun'].min()}–{bundle.train_df['tahun'].max()}) | "
        f"Unseen Test={len(bundle.test_df)} baris "
        f"({bundle.test_df['tahun'].min()}–{bundle.test_df['tahun'].max()})"
    )

    print("\n[2] Validasi & Evaluasi 4 Model Regresi pada Data Historis & Unseen Years:")
    print(bundle.comparison_df.to_string(index=False))

    print("\n[3] Laju Kenaikan Riil (Di Atas Inflasi) yang Dipelajari Regresi Log-Linear per Wilayah:")
    cagr_items = [f"{k}: {v:+.2f}%/thn" for k, v in sorted(bundle.kecamatan_real_cagr.items())]
    for i in range(0, len(cagr_items), 4):
        print("    " + " | ".join(cagr_items[i : i + 4]))

    print("\n[4] Kontribusi Faktor Makroekonomi (Residual Efek Selain Tren Waktu):")
    print(bundle.factor_coefficients_df.to_string(index=False))

    kec = str(projection["kecamatan"])
    luas = float(projection["luas_tanah_m2"])
    buy_year = int(projection["buy_year"])
    macro: Dict[str, float] = projection["macro_scenario"]  # type: ignore[assignment]
    proj_df: pd.DataFrame = projection["projection_df"]  # type: ignore[assignment]

    print("\n" + "-" * 96)
    print(
        f"[5] PERBANDINGAN BELI SEKARANG vs MASA DEPAN — {kec.upper()} | Luas: {luas:,.1f} m² | Tahun Beli: {buy_year}"
    )
    print(
        f"    Parameter Makro (Dataset): Inflasi={macro['inflasi_persen']:.2f}%/thn | BI-Rate={macro['bi_rate_persen']:.2f}% | "
        f"PDRB={macro['pertumbuhan_pdrb_persen']:.2f}% | Penduduk={macro['pertumbuhan_penduduk_persen']:.2f}% | "
        f"Infra={macro['indeks_infrastruktur']:.2f}/10"
    )
    print(
        f"    Estimasi Wajar Model ({buy_year}): Rp {projection['model_fair_price_m2_juta']:,.2f} Juta/m² | "
        f"Modal Beli Acuan: Rp {projection['buy_price_m2_juta']:,.2f} Juta/m² "
        f"(Total: {format_rupiah_juta(float(projection['buy_total_juta']))})"
    )
    print("-" * 96)

    display_df = pd.DataFrame(
        {
            "Horizon": [f"+{h} thn" if h > 0 else "Beli (0)" for h in proj_df["Horizon (+Tahun)"]],
            "Tahun": proj_df["Tahun"],
            "Harga/m² (Nom)": [format_rupiah_juta(v) for v in proj_df["Harga/m² Nominal (Jt Rp)"]],
            "Total Nilai (Nominal)": [format_rupiah_juta(v) for v in proj_df["Total Nilai Nominal (Jt Rp)"]],
            f"Daya Beli Setara {buy_year}": [
                format_rupiah_juta(v) for v in proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"]
            ],
            "Naik (Nom)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Nominal (x)"]],
            "Naik (Riil)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Riil (x)"]],
            "CAGR Nom": [f"{v:.2f}%/thn" for v in proj_df["CAGR Nominal (%/thn)"]],
        }
    )
    print(display_df.to_string(index=False))

    last_row = proj_df.iloc[-1]
    h_last = int(last_row["Horizon (+Tahun)"])
    if h_last > 0:
        print("\n>>> RINGKASAN PERBANDINGAN UTAMA:")
        print(
            f"    Jika membeli tanah {luas:,.0f} m² di {kec} pada tahun {buy_year} seharga "
            f"{format_rupiah_juta(float(projection['buy_total_juta']))}:"
        )
        print(
            f"    -> Pada tahun {int(last_row['Tahun'])} (+{h_last} tahun kemudian), "
            f"estimasi nilai nominalnya menjadi {format_rupiah_juta(float(last_row['Total Nilai Nominal (Jt Rp)']))} "
            f"({last_row['Kelipatan Nominal (x)']:,.2f}x lipat, CAGR {last_row['CAGR Nominal (%/thn)']:.2f}%/thn)."
        )
        print(
            f"    -> Dalam daya beli riil setara tahun {buy_year} (setelah faktor inflasi {macro['inflasi_persen']:.2f}%/thn), "
            f"nilainya setara {format_rupiah_juta(float(last_row['Total Nilai Riil Daya Beli Kini (Jt Rp)']))} "
            f"({last_row['Kelipatan Riil (x)']:,.2f}x lipat)."
        )
        print(
            f"    -> Rentang Skenario (Konservatif s/d Optimis): "
            f"{format_rupiah_juta(float(last_row['Skenario Konservatif Total (Jt Rp)']))} s/d "
            f"{format_rupiah_juta(float(last_row['Skenario Optimis Total (Jt Rp)']))}"
        )

    print("\n[6] Perbandingan Ekstrapolasi 4 Model Regresi (Total Nilai Nominal):")
    comp_df: pd.DataFrame = projection["model_comparison_df"]  # type: ignore[assignment]
    comp_display = comp_df.copy()
    for m_name in MODEL_ORDER:
        comp_display[m_name] = [format_rupiah_juta(v) for v in comp_df[m_name]]
    print(comp_display.to_string(index=False))
    print(
        "    Catatan Evaluasi: Regresi Linier Sederhana mengabaikan lokasi & makro; Regresi Linier Berganda\n"
        "    tumbuh secara aditif; Regresi Polinomial cocok di rentang pendek; sedangkan Regresi Log-Linear Makro\n"
        "    memodelkan pertumbuhan majemuk (compounding) harga tanah dan inflasi secara realistis untuk ratusan tahun.\n"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prediksi pola harga tanah jangka panjang (beberapa tahun hingga ratusan tahun) berbasis AI (Regresi)."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path file Excel (.xlsx) atau CSV dataset historis.")
    parser.add_argument("--kecamatan", type=str, default=None, help="Nama kecamatan/wilayah pada dataset.")
    parser.add_argument("--luas", type=float, default=100.0, help="Luas tanah dalam m² (default: 100).")
    parser.add_argument("--tahun-beli", type=int, default=2026, help="Tahun pembelian awal (default: 2026).")
    parser.add_argument(
        "--harga-beli-m2",
        type=float,
        default=None,
        help="Opsional: harga beli aktual saat ini dalam Juta Rp/m² (jika kosong, pakai estimasi model).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        nargs="+",
        default=[5, 10, 25, 50, 100],
        help="Daftar horizon tahun ke depan (contoh: --horizon 5 10 25 50 100 200).",
    )
    parser.add_argument("--inflasi", type=float, default=None, help="Asumsi rata-rata inflasi tahunan (%%/thn).")
    parser.add_argument("--bi-rate", type=float, default=None, help="Asumsi rata-rata BI-Rate (%%).")
    parser.add_argument("--pdrb", type=float, default=None, help="Asumsi pertumbuhan PDRB / ekonomi (%%/thn).")
    parser.add_argument("--penduduk", type=float, default=None, help="Asumsi pertumbuhan penduduk (%%/thn).")
    parser.add_argument("--infrastruktur", type=float, default=None, help="Skor indeks infrastruktur (1-10).")
    parser.add_argument("--plot", action="store_true", help="Simpan grafik proyeksi & validasi PNG ke folder outputs/.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Opsional: simpan tabel hasil proyeksi ke file CSV.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Jalankan langsung tanpa prompt interaktif di terminal.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    dataset_path = args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset

    if args.non_interactive or args.kecamatan is not None:
        bundle = train_and_evaluate_models(dataset_path)
        kec = args.kecamatan if args.kecamatan is not None else bundle.kecamatan_list[0]
        macro_overrides: Dict[str, float] = {}
        if args.inflasi is not None:
            macro_overrides["inflasi_persen"] = args.inflasi
        if args.bi_rate is not None:
            macro_overrides["bi_rate_persen"] = args.bi_rate
        if args.pdrb is not None:
            macro_overrides["pertumbuhan_pdrb_persen"] = args.pdrb
        if args.penduduk is not None:
            macro_overrides["pertumbuhan_penduduk_persen"] = args.penduduk
        if args.infrastruktur is not None:
            macro_overrides["indeks_infrastruktur"] = args.infrastruktur

        projection = project_land_horizon(
            bundle=bundle,
            kecamatan=kec,
            luas_tanah_m2=args.luas,
            buy_year=args.tahun_beli,
            horizons=args.horizon,
            custom_buy_price_per_m2_juta=args.harga_beli_m2,
            macro_overrides=macro_overrides or None,
        )
        print_report(bundle, projection)

        if args.output_csv is not None:
            csv_out = args.output_csv if args.output_csv.is_absolute() else PROJECT_ROOT / args.output_csv
            csv_out.parent.mkdir(parents=True, exist_ok=True)
            projection["projection_df"].to_csv(csv_out, index=False)
            print(f"[CSV] Tabel proyeksi disimpan ke: {csv_out}")

        if args.plot:
            slug = kec.lower().replace(" ", "_")
            plot_path = DEFAULT_OUTPUT_DIR / f"proyeksi_{slug}_{args.tahun_beli}.png"
            val_path = DEFAULT_OUTPUT_DIR / "evaluasi_validasi_model.png"
            saved_proj = save_projection_plot(bundle, projection, plot_path)
            saved_val = save_validation_plot(bundle, val_path)
            print(f"[GRAFIK] Proyeksi disimpan ke: {saved_proj}")
            print(f"[GRAFIK] Validasi & evaluasi model disimpan ke: {saved_val}")
        return

    print("=== SIMULASI PROYEKSI HARGA TANAH JANGKA PANJANG (AI REGRESI) ===")
    chosen_ds_str = _prompt_text(
        "Path file dataset Excel/CSV",
        str(args.dataset.relative_to(PROJECT_ROOT)) if args.dataset.is_absolute() else str(args.dataset),
    )
    chosen_ds_path = Path(chosen_ds_str)
    if not chosen_ds_path.is_absolute():
        chosen_ds_path = PROJECT_ROOT / chosen_ds_path

    bundle = train_and_evaluate_models(chosen_ds_path)
    print("\nDaftar wilayah/kecamatan pada dataset:")
    for idx, k in enumerate(bundle.kecamatan_list, start=1):
        cagr = bundle.kecamatan_real_cagr.get(k, 0.0)
        print(f"  {idx}. {k} (CAGR riil historis: {cagr:+.2f}%/thn)")

    while True:
        choice = _prompt_text("Pilih nomor atau nama kecamatan", "1")
        if choice.isdigit() and 1 <= int(choice) <= len(bundle.kecamatan_list):
            kec = bundle.kecamatan_list[int(choice) - 1]
            break
        if choice in bundle.kecamatan_list:
            kec = choice
            break
        print("  Pilihan tidak ditemukan, masukkan nomor urut atau nama persis.")

    luas = _prompt_float("Luas tanah yang ingin dibeli (m²)", 100.0)
    buy_year = _prompt_int("Tahun pembelian", 2026)

    preview_proj = project_land_horizon(bundle, kec, luas, buy_year, horizons=[0])
    fair_m2 = preview_proj["model_fair_price_m2_juta"]
    print(f"  -> Estimasi wajar model AI untuk {kec} tahun {buy_year}: Rp {fair_m2:,.2f} Juta/m²")
    custom_price_raw = input(
        "Harga beli aktual per m² dalam Juta Rp (kosongkan/Enter untuk pakai estimasi model): "
    ).strip().replace(",", ".")
    custom_buy_m2: Optional[float] = float(custom_price_raw) if custom_price_raw else None

    horizons_str = _prompt_text("Horizon proyeksi dalam tahun (pisahkan koma)", "5,10,25,50,100")
    horizons = _parse_horizons_str(horizons_str)

    kec_macro = bundle.kecamatan_macro_defaults[kec]
    ubah_makro = _prompt_text("Override parameter makro secara manual (skenario kustom)? (y/n)", "n").lower()
    macro_overrides = {}
    if ubah_makro.startswith("y"):
        macro_overrides["inflasi_persen"] = _prompt_float("  Inflasi rata-rata (%/thn)", kec_macro["inflasi_persen"])
        macro_overrides["bi_rate_persen"] = _prompt_float("  BI-Rate (%)", kec_macro["bi_rate_persen"])
        macro_overrides["pertumbuhan_pdrb_persen"] = _prompt_float("  Pertumbuhan PDRB (%/thn)", kec_macro["pertumbuhan_pdrb_persen"])
        macro_overrides["pertumbuhan_penduduk_persen"] = _prompt_float("  Pertumbuhan penduduk (%/thn)", kec_macro["pertumbuhan_penduduk_persen"])
        macro_overrides["indeks_infrastruktur"] = _prompt_float("  Skor indeks infrastruktur (1-10)", kec_macro["indeks_infrastruktur"])

    projection = project_land_horizon(
        bundle=bundle,
        kecamatan=kec,
        luas_tanah_m2=luas,
        buy_year=buy_year,
        horizons=horizons,
        custom_buy_price_per_m2_juta=custom_buy_m2,
        macro_overrides=macro_overrides or None,
    )
    print_report(bundle, projection)

    simpan_plot = _prompt_text("Simpan grafik proyeksi & validasi ke PNG? (y/n)", "y").lower()
    if simpan_plot.startswith("y"):
        slug = kec.lower().replace(" ", "_")
        plot_path = DEFAULT_OUTPUT_DIR / f"proyeksi_{slug}_{buy_year}.png"
        val_path = DEFAULT_OUTPUT_DIR / "evaluasi_validasi_model.png"
        saved_proj = save_projection_plot(bundle, projection, plot_path)
        saved_val = save_validation_plot(bundle, val_path)
        print(f"[GRAFIK] Proyeksi disimpan ke: {saved_proj}")
        print(f"[GRAFIK] Validasi & evaluasi model disimpan ke: {saved_val}")


if __name__ == "__main__":
    main()
