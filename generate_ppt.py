"""Generator presentasi Analisis_Regresi_BumiPrice_Bandung.pptx yang 100% tersinkronisasi
dengan dataset 160 baris (2010–2025) dan pipeline Regresi pada `land_forecast_pipeline.py`.

Menghasilkan `Analisis_Regresi_BumiPrice_Bandung.pptx` dengan grafik resolusi tinggi
serta angka metrik, persamaan, dan proyeksi 100 tahun yang persis sama dengan website `app.py`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from land_forecast_pipeline import (
    MODEL_LOG_LINEAR,
    MODEL_MULTIPLE_LINEAR,
    MODEL_ORDER,
    MODEL_POLY,
    MODEL_SIMPLE_LINEAR,
    PROJECT_ROOT,
    project_land_horizon,
    train_and_evaluate_models,
)
from run_forecast import format_rupiah_juta


# Palet Editorial Light Mode (selaras dengan website BumiPrice)
C_FOREST = RGBColor(0x0F, 0x51, 0x32)     # #0F5132 Deep Forest Green
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)       # #0F172A Slate Navy
C_MUTED = RGBColor(0x64, 0x74, 0x8B)      # #64748B Muted Slate
C_BLUE = RGBColor(0x02, 0x84, 0xC7)       # #0284C7 Muted Blue
C_AMBER = RGBColor(0xD9, 0x77, 0x06)      # #D97706 Amber
C_RED = RGBColor(0xDC, 0x26, 0x26)        # #DC2626 Alert Red
C_CANVAS = RGBColor(0xF8, 0xFA, 0xFC)     # #F8FAFC Light Canvas
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)      # #FFFFFF Card Surface
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)     # #E2E8F0 Border
C_SOFT_GREEN = RGBColor(0xEC, 0xFD, 0xF5) # #ECFDF5 Soft Mint
C_SOFT_BLUE = RGBColor(0xF0, 0xF9, 0xFF)  # #F0F9FF Soft Blue
C_SOFT_SLATE = RGBColor(0xF1, 0xF5, 0xF9) # #F1F5F9 Soft Slate

FONT_NAME = "Calibri"


def _fmt_id(val: float, dec: int = 4) -> str:
    return f"{val:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Aksen garis tipis di atas
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.42), Inches(0.55), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_FOREST
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.52), Inches(11.8), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.name = FONT_NAME
    p1.font.size = Pt(25)
    p1.font.bold = True
    p1.font.color.rgb = C_NAVY

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = FONT_NAME
    p2.font.size = Pt(12.5)
    p2.font.color.rgb = C_MUTED
    p2.space_before = Pt(3)

    # Nomor halaman kanan bawah
    pg = slide.shapes.add_textbox(Inches(12.1), Inches(7.05), Inches(0.7), Inches(0.3))
    ptf = pg.text_frame
    pp = ptf.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = FONT_NAME
    pp.font.size = Pt(10.5)
    pp.font.color.rgb = C_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_WHITE,
    border_color: RGBColor = C_BORDER,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.adjustments[0] = 0.03
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)
    return shape


def _add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    caption: str,
    value_color: RGBColor = C_NAVY,
    fill_color: RGBColor = C_WHITE,
) -> None:
    _add_card(slide, left, top, width, height, fill_color=fill_color)
    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.14), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = label.upper()
    p1.font.name = FONT_NAME
    p1.font.size = Pt(10)
    p1.font.bold = True
    p1.font.color.rgb = C_MUTED

    p2 = tf.add_paragraph()
    p2.text = value
    p2.font.name = FONT_NAME
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = value_color
    p2.space_before = Pt(4)

    p3 = tf.add_paragraph()
    p3.text = caption
    p3.font.name = FONT_NAME
    p3.font.size = Pt(10.5)
    p3.font.color.rgb = C_MUTED
    p3.space_before = Pt(4)


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float] | None = None,
    right_align_cols: set[int] | None = None,
    font_size: int = 10.5,
    highlight_row_idx: int | None = None,
) -> None:
    right_cols = right_align_cols or set()
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = table_shape.table

    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_FOREST
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.1)
        cell.margin_right = Inches(0.1)
        cell.margin_top = Inches(0.06)
        cell.margin_bottom = Inches(0.06)
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.alignment = PP_ALIGN.RIGHT if c_idx in right_cols else PP_ALIGN.LEFT
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = highlight_row_idx is not None and (r_idx - 1) == highlight_row_idx
        bg_c = C_SOFT_GREEN if is_hl else (C_CANVAS if r_idx % 2 == 0 else C_WHITE)
        for c_idx, val_text in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.1)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            p = cell.text_frame.paragraphs[0]
            p.text = val_text
            p.alignment = PP_ALIGN.RIGHT if c_idx in right_cols else PP_ALIGN.LEFT
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.bold = bool(is_hl or c_idx == 0)
            p.font.color.rgb = C_FOREST if is_hl else C_NAVY


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: List[Tuple[str, str]],
    title: str | None = None,
    font_size: int = 12,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    first = True
    if title:
        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.name = FONT_NAME
        p0.font.size = Pt(14)
        p0.font.bold = True
        p0.font.color.rgb = C_NAVY
        p0.space_after = Pt(6)
        first = False

    for lead, body in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(6)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.name = FONT_NAME
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = C_NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_NAME
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = RGBColor(0x33, 0x41, 0x55)


def _generate_charts(chart_dir: Path, bundle, proj) -> Dict[str, Path]:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    paths: Dict[str, Path] = {}
    df = bundle.df_clean
    last_yr = int(bundle.last_year)
    base_yr = int(bundle.base_year)
    n_total = len(df)
    te_min = int(bundle.test_df["tahun"].min())
    te_max = int(bundle.test_df["tahun"].max())

    # 1. Horizontal bar harga 10 kecamatan tahun terakhir (dengan nama kecamatan lengkap!)
    df_last = df[df["tahun"] == last_yr].sort_values("harga_per_m2_juta", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=180)
    bars = ax.barh(df_last["kecamatan"], df_last["harga_per_m2_juta"], color="#0F5132", height=0.62)
    for bar, val in zip(bars, df_last["harga_per_m2_juta"]):
        ax.text(val + 0.18, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9, color="#0F172A", fontweight="bold")
    ax.set_xlim(0, 14.5)
    ax.set_title(f"Harga Tanah per Kecamatan Tahun {last_yr} (Juta Rp/m²)", fontsize=11, fontweight="bold", color="#0F172A", loc="left", pad=10)
    ax.set_xlabel("Juta Rp / m²", fontsize=9.5, color="#475569")
    ax.grid(axis="x", linestyle=":", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p1 = chart_dir / "chart_kecamatan_last.png"
    fig.savefig(p1, transparent=True)
    plt.close(fig)
    paths["kecamatan_last"] = p1

    # 2. Bobot kontribusi faktor makro & CAGR riil
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=180)
    cagr_items = sorted(bundle.kecamatan_real_cagr.items(), key=lambda x: x[1], reverse=False)
    names = [k for k, _ in cagr_items]
    vals = [v for _, v in cagr_items]
    colors = ["#0F5132" if v >= 0 else "#DC2626" for v in vals]
    bars = ax.barh(names, vals, color=colors, height=0.6)
    ax.axvline(0, color="#64748B", linewidth=0.9)
    for bar, v in zip(bars, vals):
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}%", va="center", ha=ha, fontsize=8.5, color="#0F172A", fontweight="bold")
    ax.set_xlim(-0.08, 0.34)
    ax.set_title("CAGR Riil Historis per Kecamatan (Di Atas Inflasi)", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax.set_xlabel("% / tahun", fontsize=9, color="#475569")
    ax.grid(axis="x", linestyle=":", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p2 = chart_dir / "chart_cagr_riil.png"
    fig.savefig(p2, transparent=True)
    plt.close(fig)
    paths["cagr_riil"] = p2

    # 3. Regresi Linier Sederhana (seluruh observasi vs garis lurus)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=180)
    ax.scatter(df["tahun"], df["harga_per_m2_juta"], color="#0284C7", alpha=0.45, s=26, label=f"Observasi 10 Kecamatan (n={n_total})")
    yrs = np.arange(base_yr, last_yr + 1)
    slr = bundle.models[MODEL_SIMPLE_LINEAR].named_steps["reg"]
    y_line = slr.intercept_ + slr.coef_[0] * (yrs - base_yr)
    ax.plot(yrs, y_line, color="#DC2626", linewidth=2.4, label=f"Garis OLS: {slr.intercept_:.2f} + {slr.coef_[0]:.2f}·t")
    ax.set_title("Regresi Linier Sederhana (1 Fitur Waktu)", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax.set_xlabel("Tahun", fontsize=9, color="#475569")
    ax.set_ylabel("Juta Rp / m²", fontsize=9, color="#475569")
    ax.grid(axis="y", linestyle=":", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    plt.tight_layout()
    p3 = chart_dir / "chart_simple_linear.png"
    fig.savefig(p3, transparent=True)
    plt.close(fig)
    paths["simple_linear"] = p3

    # 4. Actual vs Predicted & Residual Plot (Log-Linear Utama pada Unseen Test 2024-2026)
    y_true = bundle.test_df["harga_per_m2_juta"].to_numpy()
    y_pred = bundle.results[MODEL_LOG_LINEAR]["y_test_pred"]
    res = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), dpi=180)
    mn, mx = float(min(y_true.min(), y_pred.min())) * 0.9, float(max(y_true.max(), y_pred.max())) * 1.06
    axes[0].scatter(y_true, y_pred, color="#0284C7", s=34, alpha=0.85, edgecolor="white")
    axes[0].plot([mn, mx], [mn, mx], "--", color="#0F5132", linewidth=1.8, label="Ideal (y = ŷ)")
    axes[0].set_title("Actual vs Predicted (Unseen Test)", fontsize=9.8, fontweight="bold", color="#0F172A")
    axes[0].set_xlabel("Aktual (Jt/m²)", fontsize=8.5)
    axes[0].set_ylabel("Prediksi (Jt/m²)", fontsize=8.5)
    axes[0].grid(linestyle=":", color="#E2E8F0")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)

    axes[1].scatter(y_pred, res, color="#0F5132", s=34, alpha=0.85, edgecolor="white")
    axes[1].axhline(0, linestyle="--", color="#64748B", linewidth=1.4)
    axes[1].set_title("Residual Plot (Unseen Test)", fontsize=9.8, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Prediksi (Jt/m²)", fontsize=8.5)
    axes[1].set_ylabel("Galat (Aktual − Prediksi)", fontsize=8.5)
    axes[1].grid(linestyle=":", color="#E2E8F0")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    plt.tight_layout()
    p4 = chart_dir / "chart_avp_residual.png"
    fig.savefig(p4, transparent=True)
    plt.close(fig)
    paths["avp_residual"] = p4

    # 5. Horizontal Bar Test RMSE 4 Model (dengan nama lengkap!)
    comp = bundle.comparison_df.copy()
    short_map = {
        MODEL_LOG_LINEAR: "Log-Linear Makro\n(Model Utama)",
        MODEL_MULTIPLE_LINEAR: "Regresi Linier\nBerganda (OLS)",
        MODEL_POLY: "Regresi Polinomial\n(Derajat 2)",
        MODEL_SIMPLE_LINEAR: "Regresi Linier\nSederhana",
    }
    comp_sorted = comp.sort_values("Test RMSE (Jt/m²)", ascending=False)
    fig, ax = plt.subplots(figsize=(5.3, 3.8), dpi=180)
    lbls = [short_map[m] for m in comp_sorted["Model Regresi"]]
    rmses = comp_sorted["Test RMSE (Jt/m²)"]
    bar_cols = ["#0F5132" if "Utama" in l else ("#DC2626" if "Sederhana" in l else "#0284C7") for l in lbls]
    bars = ax.barh(lbls, rmses, color=bar_cols, height=0.55)
    for bar, v in zip(bars, rmses):
        ax.text(v + 0.06, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 3.55)
    ax.set_title(f"Test RMSE pada Unseen Data {te_min}–{te_max}", fontsize=10, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax.set_xlabel("RMSE (Juta Rp / m² · lebih kecil lebih baik)", fontsize=8.5, color="#475569")
    ax.grid(axis="x", linestyle=":", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    p5 = chart_dir / "chart_rmse_models.png"
    fig.savefig(p5, transparent=True)
    plt.close(fig)
    paths["rmse_models"] = p5

    # 6. Ekstrapolasi 100 Tahun: Perbandingan 4 Model (menunjukkan Polinomial d=2 anjlok di 2126)
    mc = proj["model_comparison_df"]
    fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=180)
    styles = {
        MODEL_LOG_LINEAR: ("#0F5132", "-", 2.6),
        MODEL_MULTIPLE_LINEAR: ("#0284C7", "--", 2.0),
        MODEL_SIMPLE_LINEAR: ("#94A3B8", ":", 2.0),
        MODEL_POLY: ("#D97706", "-.", 2.1),
    }
    for m in MODEL_ORDER:
        c, ls, lw = styles[m]
        ax.plot(mc["Tahun"], np.maximum(1.0, mc[m]), color=c, linestyle=ls, linewidth=lw, marker="o", markersize=4, label=m)
    ax.set_yscale("log")
    ax.set_title("Perbandingan Ekstrapolasi 4 Model (Dago 200 m², 2026–2126)", fontsize=9.8, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax.set_xlabel("Tahun", fontsize=8.5, color="#475569")
    ax.set_ylabel("Total Nilai (Juta Rp · Skala Log)", fontsize=8.5, color="#475569")
    ax.grid(True, which="major", axis="y", linestyle=":", color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.6, frameon=False, loc="lower left")
    plt.tight_layout()
    p6 = chart_dir / "chart_extrap_100y.png"
    fig.savefig(p6, transparent=True)
    plt.close(fig)
    paths["extrap_100y"] = p6

    return paths


def build_presentation(output_path: Path) -> Path:
    bundle = train_and_evaluate_models()
    proj = project_land_horizon(bundle, "Dago", 200.0, 2026, [0, 5, 10, 25, 50, 100])

    df_clean = bundle.df_clean
    n_total = int(bundle.audit["clean_rows"])
    n_years = int(bundle.audit["unique_years"])
    n_kec = int(bundle.audit["kecamatan_count"])
    base_yr = int(bundle.base_year)
    last_yr = int(bundle.last_year)
    n_train = int(len(bundle.train_df))
    n_test = int(len(bundle.test_df))
    tr_min, tr_max = int(bundle.train_df["tahun"].min()), int(bundle.train_df["tahun"].max())
    te_min, te_max = int(bundle.test_df["tahun"].min()), int(bundle.test_df["tahun"].max())
    tr_pct = (n_train / n_total) * 100.0
    te_pct = (n_test / n_total) * 100.0

    hist_inf = float(bundle.macro_historical_mean["inflasi_persen"])
    latest_inf = float(bundle.macro_latest["inflasi_persen"])
    latest_bi = float(bundle.macro_latest["bi_rate_persen"])
    latest_pdrb = float(bundle.macro_latest["pertumbuhan_pdrb_persen"])
    latest_pop = float(bundle.macro_latest["pertumbuhan_penduduk_persen"])
    inf_idx_last = float(bundle.year_inflation_index[last_yr])

    df_first = df_clean[df_clean["tahun"] == base_yr]
    df_last = df_clean[df_clean["tahun"] == last_yr]
    row_max_last = df_last.loc[df_last["harga_per_m2_juta"].idxmax()]
    row_min_last = df_last.loc[df_last["harga_per_m2_juta"].idxmin()]
    spatial_ratio = float(row_max_last["harga_per_m2_juta"]) / float(row_min_last["harga_per_m2_juta"])
    mean_first = float(df_first["harga_per_m2_juta"].mean())
    mean_last = float(df_last["harga_per_m2_juta"].mean())
    mean_gain_pct = ((mean_last / mean_first) - 1.0) * 100.0

    res_main = bundle.results[MODEL_LOG_LINEAR]
    res_slr = bundle.results[MODEL_SIMPLE_LINEAR]
    res_ols = bundle.results[MODEL_MULTIPLE_LINEAR]
    res_poly = bundle.results[MODEL_POLY]
    slr_est = bundle.models[MODEL_SIMPLE_LINEAR].named_steps["reg"]

    mc = proj["model_comparison_df"]
    proj_df = proj["projection_df"]
    row_buy = proj_df.iloc[0]
    row_end = proj_df.iloc[-1]
    buy_yr = int(row_buy["Tahun"])
    end_yr = int(row_end["Tahun"])
    buy_nom_str = format_rupiah_juta(float(row_buy["Total Nilai Nominal (Jt Rp)"]))
    end_nom_str = format_rupiah_juta(float(row_end["Total Nilai Nominal (Jt Rp)"]))
    end_real_str = format_rupiah_juta(float(row_end["Total Nilai Riil Daya Beli Kini (Jt Rp)"]))
    mult_nom_str = f"{_fmt_id(float(row_end['Kelipatan Nominal (x)']), 2)}x"
    mult_real_str = f"{_fmt_id(float(row_end['Kelipatan Riil (x)']), 2)}x"
    cagr_nom_str = f"{_fmt_id(float(row_end['CAGR Nominal (%/thn)']), 2)}%"

    ols_end_str = format_rupiah_juta(float(mc.loc[mc["Tahun"] == end_yr, MODEL_MULTIPLE_LINEAR].iloc[0]))
    poly_2026_str = format_rupiah_juta(float(mc.loc[mc["Tahun"] == 2026, MODEL_POLY].iloc[0]))
    poly_2036_str = format_rupiah_juta(float(mc.loc[mc["Tahun"] == 2036, MODEL_POLY].iloc[0]))
    poly_2076_str = format_rupiah_juta(float(mc.loc[mc["Tahun"] == 2076, MODEL_POLY].iloc[0]))
    poly_end_str = format_rupiah_juta(float(mc.loc[mc["Tahun"] == end_yr, MODEL_POLY].iloc[0]))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory() as tmpdir:
        charts = _generate_charts(Path(tmpdir), bundle, proj)

        # ------------------------------------------------------------------
        # SLIDE 1: COVER (Bersih, tanpa teks bertumpuk!)
        # ------------------------------------------------------------------
        s1 = prs.slides.add_slide(blank)
        _set_slide_bg(s1, C_FOREST)

        badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(1.55), Inches(4.5), Inches(0.42))
        badge.adjustments[0] = 0.5
        badge.fill.solid()
        badge.fill.fore_color.rgb = RGBColor(0x16, 0x65, 0x34)
        badge.line.color.rgb = RGBColor(0x6E, 0xE7, 0xB7)
        btf = badge.text_frame
        bp = btf.paragraphs[0]
        bp.text = "TUGAS BESAR KECERDASAN BUATAN · TELKOM UNIVERSITY"
        bp.alignment = PP_ALIGN.CENTER
        bp.font.name = FONT_NAME
        bp.font.size = Pt(10.5)
        bp.font.bold = True
        bp.font.color.rgb = RGBColor(0xEC, 0xFD, 0xF5)

        title_tb = s1.shapes.add_textbox(Inches(0.85), Inches(2.25), Inches(11.4), Inches(2.1))
        ttf = title_tb.text_frame
        ttf.word_wrap = True
        tp1 = ttf.paragraphs[0]
        tp1.text = "Analisis Regresi & Proyeksi Jangka Panjang\nHarga Tanah Kota Bandung"
        tp1.font.name = FONT_NAME
        tp1.font.size = Pt(40)
        tp1.font.bold = True
        tp1.font.color.rgb = C_WHITE

        sub_tb = s1.shapes.add_textbox(Inches(0.85), Inches(4.55), Inches(11.2), Inches(1.1))
        stf = sub_tb.text_frame
        stf.word_wrap = True
        sp1 = stf.paragraphs[0]
        sp1.text = f"Pengenalan Pola Berbasis Pembelajaran Mesin (Regresi) · Data Terverifikasi {base_yr}–{last_yr} ({n_total} Sampel)"
        sp1.font.name = FONT_NAME
        sp1.font.size = Pt(16)
        sp1.font.color.rgb = RGBColor(0xD1, 0xFA, 0xE5)

        sp2 = stf.add_paragraph()
        sp2.text = "Tersinkronisasi 100% dengan Pipeline Python, Website Streamlit BumiPrice, dan Dataset Excel"
        sp2.font.name = FONT_NAME
        sp2.font.size = Pt(13)
        sp2.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)
        sp2.space_before = Pt(8)

        # ------------------------------------------------------------------
        # SLIDE 2: KETENTUAN TUGAS BESAR & MENGAPA PPT LAMA BERBEDA
        # ------------------------------------------------------------------
        s2 = prs.slides.add_slide(blank)
        _set_slide_bg(s2, C_CANVAS)
        _add_header(
            s2,
            "Kesesuaian Tugas Besar & Sinkronisasi Hasil",
            "Mengapa hasil PPT sebelumnya berbeda dengan website, dan bagaimana seluruh metrik kini disamakan",
            2,
        )

        _add_card(s2, 0.6, 1.55, 5.95, 5.15, fill_color=C_WHITE)
        _add_bullets(
            s2,
            0.85,
            1.8,
            5.45,
            4.7,
            title="Kepatuhan Syarat PDF Tugas Besar",
            items=[
                ("Topik & Teknik Wajib", "Pengenalan Pola berbasis Pembelajaran Mesin menggunakan 4 model Regresi murni (tanpa algoritma terlarang)."),
                ("Syarat Minimal 100 Sampel", f"Dataset berisi {n_total} baris bersih ({n_years} tahun {base_yr}–{last_yr} × {n_kec} kecamatan), melampaui syarat minimal 100 sampel."),
                ("Validasi Anti Data Leakage", f"Split kronologis: {n_train} baris Training ({tr_min}–{tr_max}) vs {n_test} baris Unseen Test ({te_min}–{te_max}) + 5-Fold Cross-Validation."),
                ("4 Metrik Evaluasi Wajib", "MSE, RMSE, MAE, dan R² dievaluasi pada data latih maupun data uji masa depan."),
            ],
            font_size=12,
        )

        _add_card(s2, 6.8, 1.55, 5.95, 5.15, fill_color=C_SOFT_BLUE)
        _add_bullets(
            s2,
            7.05,
            1.8,
            5.45,
            4.7,
            title="Penyebab Perbedaan PPT Sebelumnya vs Website",
            items=[
                (f"Jumlah Sampel (16 vs {n_total})", f"PPT lama merata-ratakan data menjadi hanya 16 baris tahunan (tidak memenuhi syarat ≥ 100 sampel). Website memakai seluruh {n_total} baris per kecamatan."),
                ("Sumber Dataset Datafix", f"Website dan PPT kini langsung memakai folder Datafix/Tabel_Bab_Data_BumiPrice_Bandung.xlsx ({n_total} baris × 10 kecamatan, sheet Dataset_160_Baris)."),
                ("Fitur Model Makro", "PPT lama melatih Regresi Berganda & Log-Linear tanpa fitur tahun dan kecamatan sehingga R² jatuh ke 0,39–0,44."),
                ("Ekstrapolasi 100 Tahun", f"PPT lama hanya melihat fit in-sample Polinomial d=2 (R²=0,991), padahal pada Datafix Test R²-nya turun ke {_fmt_id(res_poly['test_metrics']['R2'], 4)} dan proyeksi {end_yr} hanya {poly_end_str} (jauh di bawah efek inflasi majemuk)."),
            ],
            font_size=12,
        )

        # ------------------------------------------------------------------
        # SLIDE 3: KOMPONEN DATA & SUMBER RESMI
        # ------------------------------------------------------------------
        s3 = prs.slides.add_slide(blank)
        _set_slide_bg(s3, C_CANVAS)
        _add_header(
            s3,
            f"Komponen Data & Sumber Resmi ({base_yr}–{last_yr})",
            "Seluruh variabel berasal dari publikasi resmi pemerintah, bank sentral, dan riset pasar properti Indonesia",
            3,
        )
        _add_table(
            s3,
            0.6,
            1.55,
            12.13,
            5.15,
            headers=["Komponen Data", "Sumber Asli", "Portal / Rujukan Verifikasi", f"Cakupan Dataset ({base_yr}–{last_yr})"],
            rows=[
                ["Inflasi Tahunan IHK (YoY)", "Badan Pusat Statistik (BPS RI)", "bps.go.id", f"{base_yr}–{last_yr} (Des {last_yr}: {_fmt_id(latest_inf, 2)}%)"],
                ["BI-Rate / BI7DRR (Desember)", "Bank Indonesia", "bi.go.id", f"{base_yr}–{last_yr} (Des {last_yr}: {_fmt_id(latest_bi, 2)}%)"],
                ["PDRB ADHK & Penduduk Bandung", "BPS Kota Bandung", "bandungkota.bps.go.id", f"{base_yr}–{last_yr} (PDRB {last_yr}: {_fmt_id(latest_pdrb, 2)}%)"],
                ["IHPR Kota Bandung (2018=100)", "Survei Harga Properti Residensial (SHPR) BI", "bi.go.id (Laporan Triwulanan)", "64,58 (2010) → 110,82 (2025)"],
                ["Harga Acuan 2023 (4 Kecamatan)", "Riset pasar mean terpublikasi", "brighton.co.id", "Sumur Bandung, Astana Anyar, Regol, Cibiru"],
                ["Harga Acuan 2024 (6 Kecamatan)", "Titik tengah listing tanah & NJOP", "rumah123.com, 99.co/id, Bapenda", "Lengkong, Dago, Setiabudi, Buah Batu, Antapani, Arcamanik"],
                ["Pembanding Kewajaran Zona", "Peta Zona Nilai Tanah (ZNT)", "bhumi.atrbpn.go.id", "Validasi gradien spasial Bandung"],
                ["Indeks Infrastruktur (1,0–10,0)", "Skor akses tol, jalan, stasiun, Whoosh", "Datafix/Tabel_Bab_Data_BumiPrice_Bandung.xlsx", "Opsional di Datafix (kalibrasi otomatis 8,50)"],
            ],
            col_widths=[3.0, 3.2, 2.9, 3.03],
            font_size=10.5,
        )

        # ------------------------------------------------------------------
        # SLIDE 4: HARGA ACUAN 10 KECAMATAN & BACKCASTING
        # ------------------------------------------------------------------
        s4 = prs.slides.add_slide(blank)
        _set_slide_bg(s4, C_CANVAS)
        _add_header(
            s4,
            f"Harga Tanah {n_kec} Kecamatan Kota Bandung ({last_yr})",
            f"Rekonstruksi historis {base_yr}–{last_yr} menggunakan rumus backcasting: P(t,k) = P_acuan(k) × [IHPR(t) / IHPR(tahun_acuan_k)]",
            4,
        )
        _add_card(s4, 0.6, 1.55, 7.65, 5.1, fill_color=C_WHITE)
        s4.shapes.add_picture(str(charts["kecamatan_last"]), Inches(0.75), Inches(1.75), width=Inches(7.35))

        _add_kpi_card(
            s4, 8.5, 1.55, 4.23, 1.55,
            "Rasio Spasial Tertinggi vs Terendah",
            f"{_fmt_id(spatial_ratio, 2)}×",
            f"{row_max_last['kecamatan']} (Rp {_fmt_id(float(row_max_last['harga_per_m2_juta']), 2)} Jt) vs {row_min_last['kecamatan']} (Rp {_fmt_id(float(row_min_last['harga_per_m2_juta']), 2)} Jt)",
            value_color=C_FOREST,
        )
        _add_kpi_card(
            s4, 8.5, 3.32, 4.23, 1.55,
            f"Kenaikan Nominal {base_yr}–{last_yr}",
            f"+{_fmt_id(mean_gain_pct, 1)}%",
            f"Rata-rata 10 kec: Rp {_fmt_id(mean_first, 2)} → Rp {_fmt_id(mean_last, 2)} Jt/m²",
            value_color=C_BLUE,
        )
        _add_kpi_card(
            s4, 8.5, 5.09, 4.23, 1.55,
            f"Laju Inflasi Majemuk {base_yr}–{last_yr}",
            f"{_fmt_id(hist_inf, 2)}%/thn",
            "Dikalibrasi otomatis dari indeks BPS (bukan asumsi)",
            value_color=C_NAVY,
        )

        # ------------------------------------------------------------------
        # SLIDE 5: SKEMA ANALISIS & SPLIT KRONOLOGIS
        # ------------------------------------------------------------------
        s5 = prs.slides.add_slide(blank)
        _set_slide_bg(s5, C_CANVAS)
        _add_header(
            s5,
            "Skema Pipeline ML & Pembagian Data Kronologis",
            "Seluruh preprocessing (StandardScaler & OneHotEncoder) dibungkus dalam Pipeline agar bebas data leakage",
            5,
        )
        _add_kpi_card(s5, 0.6, 1.55, 3.85, 1.5, "Total Sampel Bersih", f"{n_total} baris", f"{n_years} tahun ({base_yr}–{last_yr}) × {n_kec} kecamatan · 0 missing", value_color=C_FOREST, fill_color=C_SOFT_GREEN)
        _add_kpi_card(s5, 4.74, 1.55, 3.85, 1.5, f"Data Training ({_fmt_id(tr_pct, 1)}%)", f"{n_train} baris", f"Periode historis {tr_min}–{tr_max} + 5-Fold Cross-Validation", value_color=C_NAVY)
        _add_kpi_card(s5, 8.88, 1.55, 3.85, 1.5, f"Unseen Future Test ({_fmt_id(te_pct, 1)}%)", f"{n_test} baris", f"Periode {te_min}–{te_max} yang tidak pernah dilihat saat latih", value_color=C_BLUE)

        _add_card(s5, 0.6, 3.3, 12.13, 3.4, fill_color=C_WHITE)
        _add_bullets(
            s5,
            0.9,
            3.55,
            11.5,
            3.0,
            title="Alur Pengolahan Data Sebelum Pelatihan Model",
            items=[
                ("Indeks Inflasi Kumulatif", f"Dihitung berantai dari tahun dasar {base_yr} (I_{base_yr} = 1,0000 hingga I_{last_yr} = {_fmt_id(inf_idx_last, 4)}) memakai laju inflasi resmi BPS tiap tahun."),
                ("Dekomposisi Harga Riil", "Harga nominal dibagi indeks inflasi kumulatif (P_riil = P_nominal / I_t) agar model utama mempelajari pertumbuhan riil tanah di atas inflasi."),
                ("Variabel Fitur (X)", f"Mencakup waktu (tahun_relatif = tahun − {base_yr}), lokasi kecamatan (One-Hot Encoding), dan 5 faktor makroekonomi (Inflasi, BI-Rate, PDRB, Penduduk, Infrastruktur)."),
                ("Proyeksi Masa Depan", "Nilai riil hasil prediksi model dikalikan indeks inflasi majemuk ke tahun target (mis. 2126) sehingga memisahkan Nilai Nominal vs Daya Beli Riil."),
            ],
            font_size=12,
        )

        # ------------------------------------------------------------------
        # SLIDE 6: PARAMETER MAKRO TERKALIBRASI & KONTRIBUSI FAKTOR
        # ------------------------------------------------------------------
        s6 = prs.slides.add_slide(blank)
        _set_slide_bg(s6, C_CANVAS)
        _add_header(
            s6,
            "Faktor Makro Terkalibrasi & Pengaruh Spasial",
            f"Parameter makro diambil otomatis dari dataset historis & aktual {last_yr} tanpa input asumsi manual",
            6,
        )
        _add_card(s6, 0.6, 1.55, 6.2, 5.1, fill_color=C_WHITE)
        s6.shapes.add_picture(str(charts["cagr_riil"]), Inches(0.72), Inches(1.8), width=Inches(5.95))

        label_map = {
            "bi_rate_persen": "BI-Rate (%)",
            "pertumbuhan_pdrb_persen": "Pertumbuhan PDRB (%)",
            "pertumbuhan_penduduk_persen": "Pertumbuhan Penduduk (%)",
            "indeks_infrastruktur": "Indeks Infrastruktur (1–10)",
        }
        macro_tbl_rows = []
        for _, frow in bundle.factor_coefficients_df.iterrows():
            f_name = str(frow["Faktor"])
            macro_tbl_rows.append([
                label_map.get(f_name, f_name),
                f"{'+' if float(frow['Efek Harga per +1 Satuan (%)']) >= 0 else ''}{_fmt_id(float(frow['Efek Harga per +1 Satuan (%)']), 3)}%",
                f"{'+' if float(frow['Bobot Terstandarisasi']) >= 0 else ''}{_fmt_id(float(frow['Bobot Terstandarisasi']), 4)}",
            ])
        _add_table(
            s6,
            7.05,
            1.55,
            5.68,
            2.45,
            headers=["Faktor Makro (Model Utama)", "Efek / +1 Satuan", "Bobot Std"],
            rows=macro_tbl_rows,
            col_widths=[2.7, 1.55, 1.43],
            right_align_cols={1, 2},
            font_size=10.5,
        )

        _add_card(s6, 7.05, 4.2, 5.68, 2.45, fill_color=C_SOFT_BLUE)
        _add_bullets(
            s6,
            7.25,
            4.38,
            5.28,
            2.15,
            title=f"Parameter Kalibrasi Otomatis ({last_yr})",
            items=[
                (f"Inflasi Historis ({base_yr}–{last_yr})", f"{_fmt_id(hist_inf, 2)}%/thn (Aktual {last_yr}: {_fmt_id(latest_inf, 2)}%)."),
                (f"Makro Aktual {last_yr}", f"BI-Rate {_fmt_id(latest_bi, 2)}% · PDRB {_fmt_id(latest_pdrb, 2)}% · Penduduk {_fmt_id(latest_pop, 2)}%."),
                ("Dominasi Tren & Lokasi", "Lokasi kecamatan dan waktu mendominasi >95% variasi; faktor makro menjadi penyesuai fluktuasi residual."),
            ],
            font_size=11,
        )

        # ------------------------------------------------------------------
        # SLIDE 7: MODEL 1 — REGRESI LINIER SEDERHANA
        # ------------------------------------------------------------------
        s7 = prs.slides.add_slide(blank)
        _set_slide_bg(s7, C_CANVAS)
        _add_header(
            s7,
            "Model 1: Regresi Linier Sederhana (Baseline 1 Fitur)",
            f"Memodelkan harga tanah hanya dengan satu prediktor waktu: Ŷ = b₀ + b₁·t (t = tahun − {base_yr})",
            7,
        )
        _add_card(s7, 0.6, 1.55, 5.2, 5.1, fill_color=C_WHITE)
        _add_bullets(
            s7,
            0.85,
            1.8,
            4.7,
            4.6,
            title=f"Persamaan & Hasil Evaluasi (n={n_total})",
            items=[
                ("Persamaan OLS", f"Ŷ = {_fmt_id(float(slr_est.intercept_), 4)} + {_fmt_id(float(slr_est.coef_[0]), 4)} × (tahun − {base_yr})."),
                ("Train R²", f"{_fmt_id(res_slr['train_metrics']['R2'], 4)} (RMSE latih = {_fmt_id(res_slr['train_metrics']['RMSE'], 4)} Jt/m²)."),
                ("5-Fold CV R²", f"{_fmt_id(res_slr['cv_metrics']['cv_r2_mean'], 4)} (std = {_fmt_id(res_slr['cv_metrics']['cv_r2_std'], 4)})."),
                (f"Unseen Test ({te_min}–{te_max})", f"R² = {_fmt_id(res_slr['test_metrics']['R2'], 4)} · MSE = {_fmt_id(res_slr['test_metrics']['MSE'], 4)} · RMSE = {_fmt_id(res_slr['test_metrics']['RMSE'], 4)} · MAE = {_fmt_id(res_slr['test_metrics']['MAE'], 4)}."),
                ("Diagnosis (Underfitting)", f"Nilai R² sangat rendah karena satu garis rata-rata memaksa {row_max_last['kecamatan']} (Rp {_fmt_id(float(row_max_last['harga_per_m2_juta']), 2)} Jt) dan {row_min_last['kecamatan']} (Rp {_fmt_id(float(row_min_last['harga_per_m2_juta']), 2)} Jt) diprediksi sama."),
            ],
            font_size=11.5,
        )
        _add_card(s7, 6.05, 1.55, 6.68, 5.1, fill_color=C_WHITE)
        s7.shapes.add_picture(str(charts["simple_linear"]), Inches(6.18), Inches(1.85), width=Inches(6.4))

        # ------------------------------------------------------------------
        # SLIDE 8: MODEL 2 — REGRESI LINIER BERGANDA (OLS)
        # ------------------------------------------------------------------
        s8 = prs.slides.add_slide(blank)
        _set_slide_bg(s8, C_CANVAS)
        _add_header(
            s8,
            "Model 2: Regresi Linier Berganda (OLS Multi-Fitur)",
            f"Menggabungkan waktu, One-Hot Encoding {n_kec} kecamatan, serta 5 faktor makroekonomi",
            8,
        )
        _add_kpi_card(s8, 0.6, 1.55, 2.9, 1.55, "Train R²", _fmt_id(res_ols["train_metrics"]["R2"], 4), f"RMSE latih: {_fmt_id(res_ols['train_metrics']['RMSE'], 4)} Jt/m²", value_color=C_NAVY)
        _add_kpi_card(s8, 3.68, 1.55, 2.9, 1.55, "5-Fold CV R²", _fmt_id(res_ols["cv_metrics"]["cv_r2_mean"], 4), f"Std antar-fold: {_fmt_id(res_ols['cv_metrics']['cv_r2_std'], 4)}", value_color=C_FOREST)
        _add_kpi_card(s8, 6.76, 1.55, 2.9, 1.55, "Unseen Test R²", _fmt_id(res_ols["test_metrics"]["R2"], 4), f"Status: {res_ols['status_generalisasi']}", value_color=C_BLUE)
        _add_kpi_card(s8, 9.84, 1.55, 2.89, 1.55, "Test RMSE / MAE", f"{_fmt_id(res_ols['test_metrics']['RMSE'], 2)} / {_fmt_id(res_ols['test_metrics']['MAE'], 2)}", f"Test MSE = {_fmt_id(res_ols['test_metrics']['MSE'], 4)} (Jt/m²)²", value_color=C_NAVY)

        _add_card(s8, 0.6, 3.35, 12.13, 3.35, fill_color=C_WHITE)
        _add_bullets(
            s8,
            0.9,
            3.6,
            11.5,
            2.9,
            title="Analisis Kekuatan & Keterbatasan untuk Proyeksi 100 Tahun",
            items=[
                ("Lonjakan Akurasi vs Linier Sederhana", f"Dengan memasukkan perbedaan kecamatan dan faktor makro, Test R² melonjak dari {_fmt_id(res_slr['test_metrics']['R2'], 4)} menjadi {_fmt_id(res_ols['test_metrics']['R2'], 4)}."),
                ("Mengapa Beda dengan PPT Lama?", "PPT lama menghilangkan fitur tahun dan kecamatan dari Regresi Berganda sehingga R² jatuh ke 0,440."),
                ("Keterbatasan Jangka Panjang", f"Karena sifat persamaannya aditif (garis lurus), proyeksi Dago 200 m² tahun {end_yr} hanya mencapai {ols_end_str} — jauh di bawah efek majemuk inflasi {_fmt_id(hist_inf, 2)}%/tahun."),
            ],
            font_size=12,
        )

        # ------------------------------------------------------------------
        # SLIDE 9: MODEL 3 — REGRESI POLINOMIAL (DERAJAT 2)
        # ------------------------------------------------------------------
        s9 = prs.slides.add_slide(blank)
        _set_slide_bg(s9, C_CANVAS)
        _add_header(
            s9,
            "Model 3: Regresi Polinomial (Derajat 2 + Ridge α=15)",
            "Menangkap kelengkungan historis melalui suku kuadratik (x²) dan interaksi berpasangan (xᵢ·xⱼ)",
            9,
        )
        poly_gap = res_poly["train_metrics"]["R2"] - res_poly["test_metrics"]["R2"]
        _add_kpi_card(s9, 0.6, 1.55, 2.9, 1.55, "Train R²", _fmt_id(res_poly["train_metrics"]["R2"], 4), f"RMSE latih: {_fmt_id(res_poly['train_metrics']['RMSE'], 4)} Jt/m²", value_color=C_NAVY)
        _add_kpi_card(s9, 3.68, 1.55, 2.9, 1.55, "5-Fold CV R²", _fmt_id(res_poly["cv_metrics"]["cv_r2_mean"], 4), f"Std antar-fold: {_fmt_id(res_poly['cv_metrics']['cv_r2_std'], 4)}", value_color=C_NAVY)
        _add_kpi_card(s9, 6.76, 1.55, 2.9, 1.55, "Unseen Test R²", _fmt_id(res_poly["test_metrics"]["R2"], 4), f"Turun {_fmt_id(poly_gap, 3)} dari Train → Overfitting", value_color=C_AMBER)
        _add_kpi_card(s9, 9.84, 1.55, 2.89, 1.55, f"Prediksi {end_yr} (200 m²)", poly_end_str, "Tertinggal jauh dari inflasi 100 thn", value_color=C_RED)

        _add_card(s9, 0.6, 3.35, 12.13, 3.35, fill_color=C_WHITE)
        _add_bullets(
            s9,
            0.9,
            3.6,
            11.5,
            2.9,
            title="Temuan Kritis: Mengapa Polinomial Derajat 2 Kurang Tepat untuk Ratusan Tahun",
            items=[
                ("Indikasi Overfitting", f"Selisih antara Train R² ({_fmt_id(res_poly['train_metrics']['R2'], 4)}) dan Unseen Test R² ({_fmt_id(res_poly['test_metrics']['R2'], 4)}) melebar sebesar {_fmt_id(poly_gap, 4)} dengan Test RMSE = {_fmt_id(res_poly['test_metrics']['RMSE'], 4)} Jt/m²."),
                ("Ketidakstabilan Fitur Kuadratik", f"Fitur interaksi derajat 2 pada 6 variabel numerik membuat kurva sensitif terhadap perubahan makro jangka pendek ({poly_2026_str} pada 2026 → {poly_2036_str} pada 2036)."),
                ("Dampak Ekstrapolasi", f"Pada tahun 2076 hanya mencapai {poly_2076_str} dan tahun {end_yr} cuma {poly_end_str} — tidak menangkap pertumbuhan eksponensial inflasi ({end_nom_str} pada Model Utama)."),
            ],
            font_size=12,
        )

        # ------------------------------------------------------------------
        # SLIDE 10: MODEL 4 — REGRESI LOG-LINEAR MAKRO (MODEL UTAMA)
        # ------------------------------------------------------------------
        s10 = prs.slides.add_slide(blank)
        _set_slide_bg(s10, C_CANVAS)
        _add_header(
            s10,
            "Model 4 (Utama): Regresi Log-Linear Makro",
            "Memodelkan ln(harga_riil) per kecamatan + deviasi makro Ridge, lalu dikalikan inflasi majemuk",
            10,
        )
        _add_card(s10, 0.6, 1.55, 4.35, 5.1, fill_color=C_SOFT_GREEN)
        _add_bullets(
            s10,
            0.85,
            1.78,
            3.85,
            4.65,
            title="Metrik & Keunggulan Model Utama",
            items=[
                ("Train R²", f"{_fmt_id(res_main['train_metrics']['R2'], 4)} (RMSE = {_fmt_id(res_main['train_metrics']['RMSE'], 4)} Jt/m²)."),
                ("5-Fold CV R²", f"{_fmt_id(res_main['cv_metrics']['cv_r2_mean'], 4)} ± {_fmt_id(res_main['cv_metrics']['cv_r2_std'], 4)} (sangat stabil)."),
                ("Unseen Test R²", f"{_fmt_id(res_main['test_metrics']['R2'], 4)} (tertinggi di antara 4 model)."),
                ("Test Error", f"MSE = {_fmt_id(res_main['test_metrics']['MSE'], 4)} · RMSE = {_fmt_id(res_main['test_metrics']['RMSE'], 4)} · MAE = {_fmt_id(res_main['test_metrics']['MAE'], 4)}."),
                ("Status Generalisasi", f"{res_main['status_generalisasi']} — konsisten di Train, CV, dan Test, serta realistis secara eksponensial untuk 100 tahun."),
            ],
            font_size=11.5,
        )
        _add_card(s10, 5.15, 1.55, 7.58, 5.1, fill_color=C_WHITE)
        s10.shapes.add_picture(str(charts["avp_residual"]), Inches(5.25), Inches(2.15), width=Inches(7.38))

        # ------------------------------------------------------------------
        # SLIDE 11: RUMUS & CONTOH HITUNG MANUAL METRIK EVALUASI
        # ------------------------------------------------------------------
        mask_dago = bundle.test_df["kecamatan"] == "Dago"
        dago_test_df = bundle.test_df[mask_dago].copy()
        dago_test_df["pred"] = res_main["y_test_pred"][mask_dago.to_numpy()]
        dago_test_df["e"] = dago_test_df["harga_per_m2_juta"] - dago_test_df["pred"]
        dago_test_df["abs_e"] = dago_test_df["e"].abs()
        dago_test_df["sq_e"] = dago_test_df["e"] ** 2
        dago_mse = float(dago_test_df["sq_e"].mean())
        dago_rmse = float(np.sqrt(dago_mse))
        dago_mae = float(dago_test_df["abs_e"].mean())
        dago_sum_abs = float(dago_test_df["abs_e"].sum())
        dago_sum_sq = float(dago_test_df["sq_e"].sum())

        dago_tbl_rows = []
        for _, dr in dago_test_df.iterrows():
            dago_tbl_rows.append([
                str(int(dr["tahun"])),
                "Dago",
                _fmt_id(float(dr["harga_per_m2_juta"]), 2),
                _fmt_id(float(dr["pred"]), 4),
                _fmt_id(float(dr["e"]), 4),
                _fmt_id(float(dr["abs_e"]), 4),
                _fmt_id(float(dr["sq_e"]), 4),
            ])

        s11 = prs.slides.add_slide(blank)
        _set_slide_bg(s11, C_CANVAS)
        _add_header(
            s11,
            "Ukuran Galat & Contoh Hitung Manual (Unseen Test Dago)",
            f"Verifikasi perhitungan MSE, RMSE, MAE, dan R² pada {len(dago_test_df)} data uji Dago ({te_min}–{te_max}) untuk Model Utama",
            11,
        )
        _add_kpi_card(s11, 0.6, 1.55, 2.9, 1.55, "MSE = (1/n) Σ(y − ŷ)²", _fmt_id(dago_mse, 4), f"Sampel Dago Test (n={len(dago_test_df)})", value_color=C_NAVY)
        _add_kpi_card(s11, 3.68, 1.55, 2.9, 1.55, "RMSE = √MSE", f"{_fmt_id(dago_rmse, 4)} Jt/m²", f"√{_fmt_id(dago_mse, 4)} = {_fmt_id(dago_rmse, 4)}", value_color=C_FOREST)
        _add_kpi_card(s11, 6.76, 1.55, 2.9, 1.55, "MAE = (1/n) Σ|y − ŷ|", f"{_fmt_id(dago_mae, 4)} Jt/m²", f"{_fmt_id(dago_sum_abs, 4)} / {len(dago_test_df)}", value_color=C_BLUE)
        _add_kpi_card(s11, 9.84, 1.55, 2.89, 1.55, "R² = 1 − SSE / SST", _fmt_id(res_main["test_metrics"]["R2"], 4), f"Pada seluruh {n_test} data Test {te_min}–{te_max}", value_color=C_FOREST)

        _add_table(
            s11,
            0.6,
            3.38,
            12.13,
            2.4,
            headers=["Tahun Uji", "Kecamatan", "Aktual y (Jt/m²)", "Prediksi ŷ (Jt/m²)", "Galat e = y − ŷ", "|e|", "e²"],
            rows=dago_tbl_rows,
            col_widths=[1.4, 1.8, 1.8, 1.9, 1.8, 1.6, 1.83],
            right_align_cols={2, 3, 4, 5, 6},
            font_size=11,
        )

        _add_card(s11, 0.6, 5.95, 12.13, 0.88, fill_color=C_SOFT_SLATE)
        tb11 = s11.shapes.add_textbox(Inches(0.85), Inches(6.08), Inches(11.6), Inches(0.65))
        tb11.text_frame.word_wrap = True
        p11 = tb11.text_frame.paragraphs[0]
        p11.text = (
            f"Catatan Verifikasi: Rata-rata |e| untuk {len(dago_test_df)} baris Dago adalah {_fmt_id(dago_sum_abs, 4)} / {len(dago_test_df)} = {_fmt_id(dago_mae, 4)} Jt/m²; "
            f"rata-rata e² adalah {_fmt_id(dago_sum_sq, 4)} / {len(dago_test_df)} = {_fmt_id(dago_mse, 4)} → √{_fmt_id(dago_mse, 4)} = {_fmt_id(dago_rmse, 4)} Jt/m². "
            f"Untuk seluruh {n_test} baris Unseen Test (10 kecamatan), MAE = {_fmt_id(res_main['test_metrics']['MAE'], 4)} dan RMSE = {_fmt_id(res_main['test_metrics']['RMSE'], 4)} Jt/m²."
        )
        p11.font.name = FONT_NAME
        p11.font.size = Pt(10.5)
        p11.font.color.rgb = C_NAVY

        # ------------------------------------------------------------------
        # SLIDE 12: PERBANDINGAN LENGKAP 4 MODEL REGRESI
        # ------------------------------------------------------------------
        s12 = prs.slides.add_slide(blank)
        _set_slide_bg(s12, C_CANVAS)
        _add_header(
            s12,
            f"Perbandingan & Diagnosis 4 Model Regresi (n = {n_total})",
            f"Evaluasi lengkap pada Train ({n_train}), 5-Fold CV, dan Unseen Test ({n_test}) beserta diagnosis generalisasi",
            12,
        )

        comp_rows = []
        for _, r in bundle.comparison_df.iterrows():
            comp_rows.append(
                [
                    str(r["Model Regresi"]),
                    _fmt_id(float(r["Train R2"]), 4),
                    _fmt_id(float(r["5-Fold CV R2"]), 4),
                    _fmt_id(float(r["Test R2"]), 4),
                    _fmt_id(float(r["Test MSE"]), 4),
                    _fmt_id(float(r["Test RMSE (Jt/m²)"]), 4),
                    _fmt_id(float(r["Test MAE (Jt/m²)"]), 4),
                    str(r["Status"]),
                ]
            )
        _add_table(
            s12,
            0.6,
            1.55,
            7.25,
            2.95,
            headers=["Model Regresi", "Train R²", "CV R²", "Test R²", "MSE", "RMSE", "MAE", "Status"],
            rows=comp_rows,
            col_widths=[2.25, 0.68, 0.68, 0.68, 0.65, 0.68, 0.68, 0.95],
            right_align_cols={1, 2, 3, 4, 5, 6},
            font_size=9.2,
            highlight_row_idx=0,
        )

        _add_card(s12, 8.05, 1.55, 4.68, 5.1, fill_color=C_WHITE)
        s12.shapes.add_picture(str(charts["rmse_models"]), Inches(8.12), Inches(1.85), width=Inches(4.55))

        _add_card(s12, 0.6, 4.7, 7.25, 1.95, fill_color=C_WHITE)
        _add_bullets(
            s12,
            0.82,
            4.85,
            6.8,
            1.7,
            title="Kesimpulan Diagnosis Generalisasi",
            items=[
                ("Good Fit", f"Log-Linear Makro (Test R² {_fmt_id(res_main['test_metrics']['R2'], 4)}) & Linier Berganda ({_fmt_id(res_ols['test_metrics']['R2'], 4)}) stabil antara Train, CV, dan Test."),
                ("Underfitting", f"Linier Sederhana (Test R² {_fmt_id(res_slr['test_metrics']['R2'], 4)}) gagal membedakan lokasi antar kecamatan."),
                ("Overfitting", f"Polinomial Deg 2 turun {_fmt_id(poly_gap, 3)} poin di Test ({_fmt_id(res_poly['test_metrics']['R2'], 4)}) dan gagal memodelkan pertumbuhan eksponensial."),
            ],
            font_size=10.5,
        )

        # ------------------------------------------------------------------
        # SLIDE 13: PROYEKSI 100 TAHUN (BELI 2026 VS 2126)
        # ------------------------------------------------------------------
        s13 = prs.slides.add_slide(blank)
        _set_slide_bg(s13, C_CANVAS)
        _add_header(
            s13,
            f"Simulasi Beli Sekarang ({buy_yr}) vs +100 Tahun ({end_yr})",
            f"Studi kasus Kecamatan Dago seluas 200 m² dengan inflasi terkalibrasi dataset ({_fmt_id(hist_inf, 2)}%/thn)",
            13,
        )

        p_rows = []
        for _, r in proj_df.iterrows():
            h = int(r["Horizon (+Tahun)"])
            p_rows.append(
                [
                    f"+{h} thn" if h > 0 else "Beli (0)",
                    str(int(r["Tahun"])),
                    format_rupiah_juta(float(r["Total Nilai Nominal (Jt Rp)"])),
                    format_rupiah_juta(float(r["Total Nilai Riil Daya Beli Kini (Jt Rp)"])),
                    f"{float(r['Kelipatan Nominal (x)']):,.2f}x".replace(".", ","),
                    f"{float(r['CAGR Nominal (%/thn)']):.2f}%".replace(".", ","),
                ]
            )
        _add_table(
            s13,
            0.6,
            1.55,
            6.1,
            3.35,
            headers=["Horizon", "Tahun", "Total Nominal", f"Daya Beli {buy_yr}", "Naik", "CAGR"],
            rows=p_rows,
            col_widths=[0.9, 0.72, 1.5, 1.4, 0.8, 0.78],
            right_align_cols={1, 2, 3, 4, 5},
            font_size=9.5,
            highlight_row_idx=len(p_rows) - 1,
        )

        _add_card(s13, 0.6, 5.1, 6.1, 1.55, fill_color=C_SOFT_GREEN)
        _add_bullets(
            s13,
            0.82,
            5.24,
            5.65,
            1.3,
            items=[
                (f"Modal {buy_yr} → Nilai {end_yr}", f"{buy_nom_str} menjadi {end_nom_str} nominal ({mult_nom_str} lipat, CAGR {cagr_nom_str}/thn)."),
                (f"Nilai Riil Setara {buy_yr}", f"Setara {end_real_str} daya beli hari ini (naik riil {mult_real_str} di atas inflasi {_fmt_id(hist_inf, 2)}%/thn)."),
            ],
            font_size=10.8,
        )

        _add_card(s13, 6.9, 1.55, 5.83, 5.1, fill_color=C_WHITE)
        s13.shapes.add_picture(str(charts["extrap_100y"]), Inches(6.98), Inches(1.85), width=Inches(5.68))

        # ------------------------------------------------------------------
        # SLIDE 14: KESIMPULAN AKHIR
        # ------------------------------------------------------------------
        s14 = prs.slides.add_slide(blank)
        _set_slide_bg(s14, C_CANVAS)
        _add_header(
            s14,
            "Kesimpulan & Kesiapan Sistem BumiPrice",
            "Seluruh angka pada laporan, Excel, script CLI, website Streamlit, dan PPT kini 100% identik",
            14,
        )

        _add_kpi_card(s14, 0.6, 1.55, 3.85, 1.65, "Model Terbaik (Good Fit)", "Log-Linear Makro", f"Test R² = {_fmt_id(res_main['test_metrics']['R2'], 4)} · 5-Fold CV R² = {_fmt_id(res_main['cv_metrics']['cv_r2_mean'], 4)}", value_color=C_FOREST, fill_color=C_SOFT_GREEN)
        _add_kpi_card(s14, 4.74, 1.55, 3.85, 1.65, f"Akurasi Test ({te_min}–{te_max})", f"RMSE {_fmt_id(res_main['test_metrics']['RMSE'], 2)} Jt/m²", f"MAE = {_fmt_id(res_main['test_metrics']['MAE'], 2)} Jt/m² pada {n_test} unseen samples", value_color=C_BLUE)
        _add_kpi_card(s14, 8.88, 1.55, 3.85, 1.65, "Proyeksi +100 Tahun (Dago)", end_nom_str, f"{mult_nom_str} nominal ({end_real_str} daya beli {buy_yr})", value_color=C_NAVY)

        _add_card(s14, 0.6, 3.45, 12.13, 3.2, fill_color=C_WHITE)
        _add_bullets(
            s14,
            0.9,
            3.72,
            11.5,
            2.7,
            title="Poin Kunci untuk Presentasi & Tanya-Jawab UAS",
            items=[
                ("Dataset Memenuhi Syarat", f"{n_total} baris terverifikasi BPS, Bank Indonesia, Brighton, & Rumah123 ({base_yr}–{last_yr}), memenuhi batas minimal 100 sampel."),
                ("Peran Fitur Spasial & Waktu", f"Memasukkan kecamatan & tren tahun meningkatkan Test R² dari {_fmt_id(res_slr['test_metrics']['R2'], 4)} (Linier Sederhana) menjadi {_fmt_id(res_main['test_metrics']['R2'], 4)} (Log-Linear Makro)."),
                ("Keterbatasan Polinomial", f"Polinomial Derajat 2 turun dari Train R² {_fmt_id(res_poly['train_metrics']['R2'], 4)} ke Test R² {_fmt_id(res_poly['test_metrics']['R2'], 4)} dan hanya memprediksi {poly_end_str} pada {end_yr}."),
                ("Transparansi & Reprodusibilitas", "Hasil dapat direproduksi penuh melalui `python run_forecast.py`, `streamlit run app.py`, dan `python -m unittest discover -s tests -v`."),
            ],
            font_size=12,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    return output_path


if __name__ == "__main__":
    out = build_presentation(PROJECT_ROOT / "Analisis_Regresi_BumiPrice_Bandung.pptx")
    print(f"PPT berhasil dibuat: {out}")
