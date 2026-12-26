"""BumiPrice — Aplikasi Analitik Proyeksi Harga Tanah Bandung.

Tugas Besar Kecerdasan Buatan (Pengenalan Pola berbasis Pembelajaran Mesin — Regresi).
Menggunakan 4 model Regresi murni dari `land_forecast_pipeline.py` tanpa mengubah
logika perhitungan, rumus regresi, ataupun struktur dataset.
"""

from __future__ import annotations

import html
import io
from typing import Dict, List

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import plotly.graph_objects as go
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
    page_title="BumiPrice — Analitik Valuasi & Proyeksi Harga Tanah",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# DESIGN TOKENS & GLOBAL CSS OVERRIDES (CLEAN EDITORIAL LIGHT MODE)
# ----------------------------------------------------------------------
TOKENS = {
    "bg_canvas": "#F8FAFC",
    "bg_surface": "#FFFFFF",
    "border_subtle": "#E2E8F0",
    "gridline": "#F1F5F9",
    "text_primary": "#0F172A",
    "text_secondary": "#64748B",
    "accent_primary": "#0F5132",
    "accent_primary_hover": "#0B3D26",
    "accent_secondary": "#0284C7",
    "accent_amber": "#D97706",
    "accent_muted": "#94A3B8",
    "badge_pos_bg": "#DCFCE7",
    "badge_pos_text": "#166534",
    "badge_info_bg": "#E0F2FE",
    "badge_info_text": "#075985",
    "badge_warn_bg": "#FEF3C7",
    "badge_warn_text": "#92400E",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --bp-bg-canvas: {TOKENS['bg_canvas']};
        --bp-bg-surface: {TOKENS['bg_surface']};
        --bp-border: {TOKENS['border_subtle']};
        --bp-text-primary: {TOKENS['text_primary']};
        --bp-text-secondary: {TOKENS['text_secondary']};
        --bp-accent: {TOKENS['accent_primary']};
        --bp-accent-sec: {TOKENS['accent_secondary']};
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Google Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        background-color: var(--bp-bg-canvas) !important;
        color: var(--bp-text-primary) !important;
    }}

    /* Canvas & Main Container Spacing */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background-color: var(--bp-bg-canvas) !important;
    }}

    [data-testid="stHeader"] {{
        background-color: rgba(248, 250, 252, 0.85) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid var(--bp-border);
    }}

    .block-container {{
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px;
    }}

    /* Sidebar Surface & Dividers */
    [data-testid="stSidebar"] {{
        background-color: var(--bp-bg-surface) !important;
        border-right: 1px solid var(--bp-border) !important;
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.5rem;
    }}

    .bp-sidebar-section {{
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--bp-text-secondary);
        margin: 1rem 0 0.5rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--bp-border);
    }}

    /* Override Streamlit Default Red Accent Across Controls */
    [data-baseweb="slider"] [role="slider"] {{
        background-color: var(--bp-accent) !important;
        border: 2px solid #FFFFFF !important;
        box-shadow: 0 0 0 1px var(--bp-accent) !important;
    }}

    [data-baseweb="slider"] > div > div > div {{
        background-color: var(--bp-accent) !important;
    }}

    [data-testid="stThumbValue"] {{
        color: var(--bp-accent) !important;
        font-variant-numeric: tabular-nums !important;
        font-weight: 600 !important;
    }}

    /* Multiselect Tags & Focus Rings */
    [data-baseweb="tag"] {{
        background-color: #ECFDF5 !important;
        color: var(--bp-accent) !important;
        border: 1px solid #A7F3D0 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums !important;
    }}

    [data-baseweb="tag"] svg {{
        fill: var(--bp-accent) !important;
    }}

    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"] > div:focus-within,
    [data-baseweb="base-input"]:focus-within,
    input:focus,
    textarea:focus {{
        border-color: var(--bp-accent) !important;
        box-shadow: 0 0 0 2px rgba(15, 81, 50, 0.14) !important;
    }}

    [data-baseweb="checkbox"] input:checked + div {{
        background-color: var(--bp-accent) !important;
        border-color: var(--bp-accent) !important;
    }}

    /* Buttons & Download Buttons */
    .stButton > button,
    .stDownloadButton > button {{
        background-color: var(--bp-bg-surface) !important;
        color: var(--bp-text-primary) !important;
        border: 1px solid var(--bp-border) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0.45rem 0.95rem !important;
        transition: border-color 150ms ease, background-color 150ms ease !important;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        border-color: var(--bp-accent) !important;
        color: var(--bp-accent) !important;
        background-color: #F0FDF4 !important;
    }}

    /* Clean Tabs with Thin Underline Indicator */
    [data-baseweb="tab-list"] {{
        gap: 1.75rem !important;
        border-bottom: 1px solid var(--bp-border) !important;
        background-color: transparent !important;
        padding-bottom: 0 !important;
        margin-bottom: 1.25rem !important;
    }}

    button[data-baseweb="tab"] {{
        background-color: transparent !important;
        color: var(--bp-text-secondary) !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 0.65rem 0.15rem !important;
        border-bottom: 2px solid transparent !important;
    }}

    button[data-baseweb="tab"]:hover {{
        color: var(--bp-text-primary) !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        color: var(--bp-accent) !important;
        border-bottom: 2px solid var(--bp-accent) !important;
    }}

    [data-baseweb="tab-highlight"] {{
        background-color: var(--bp-accent) !important;
        height: 2px !important;
    }}

    [data-baseweb="tab-border"] {{
        background-color: var(--bp-border) !important;
    }}

    /* Compact Editorial Masthead (No Heavy White Box) */
    .bp-masthead {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        padding-bottom: 1rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--bp-border);
    }}

    .bp-masthead-title {{
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: var(--bp-text-primary);
        line-height: 1.2;
    }}

    .bp-masthead-sub {{
        margin: 0.35rem 0 0 0;
        font-size: 0.9rem;
        color: var(--bp-text-secondary);
        font-weight: 400;
    }}

    .bp-meta-strip {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }}

    .bp-pill {{
        display: inline-flex;
        align-items: center;
        padding: 0.28rem 0.7rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        border: 1px solid transparent;
    }}

    .bp-pill-neutral {{
        background-color: #FFFFFF;
        color: var(--bp-text-secondary);
        border-color: var(--bp-border);
    }}

    .bp-pill-green {{
        background-color: {TOKENS['badge_pos_bg']};
        color: {TOKENS['badge_pos_text']};
    }}

    .bp-pill-blue {{
        background-color: {TOKENS['badge_info_bg']};
        color: {TOKENS['badge_info_text']};
    }}

    .bp-pill-warn {{
        background-color: {TOKENS['badge_warn_bg']};
        color: {TOKENS['badge_warn_text']};
    }}

    /* KPI Cards */
    .bp-kpi-card {{
        background-color: var(--bp-bg-surface);
        border: 1px solid var(--bp-border);
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        height: 100%;
    }}

    .bp-kpi-label {{
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--bp-text-secondary);
        margin-bottom: 0.45rem;
    }}

    .bp-kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--bp-text-primary);
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
        margin-bottom: 0.6rem;
    }}

    .bp-kpi-foot {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.8rem;
        color: var(--bp-text-secondary);
        font-variant-numeric: tabular-nums;
    }}

    /* Surface Card Containers for Charts & Tables */
    .bp-surface-header {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.65rem;
    }}

    .bp-section-title {{
        font-size: 1rem;
        font-weight: 700;
        color: var(--bp-text-primary);
        letter-spacing: -0.01em;
        margin: 0.25rem 0 0.2rem 0;
    }}

    .bp-section-caption {{
        font-size: 0.82rem;
        color: var(--bp-text-secondary);
        margin: 0 0 0.85rem 0;
        font-variant-numeric: tabular-nums;
    }}

    /* Clean Financial HTML Tables */
    .bp-table-wrap {{
        background-color: var(--bp-bg-surface);
        border: 1px solid var(--bp-border);
        border-radius: 10px;
        overflow-x: auto;
        margin-bottom: 0.9rem;
    }}

    table.bp-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
        font-variant-numeric: tabular-nums;
    }}

    table.bp-table thead th {{
        background-color: #F8FAFC;
        color: var(--bp-text-secondary);
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.045em;
        padding: 11px 16px;
        border-bottom: 1px solid var(--bp-border);
        white-space: nowrap;
    }}

    table.bp-table tbody td {{
        padding: 13px 16px;
        color: var(--bp-text-primary);
        border-bottom: 1px solid #F1F5F9;
        vertical-align: middle;
        white-space: nowrap;
    }}

    table.bp-table tbody tr:last-child td {{
        border-bottom: none;
    }}

    table.bp-table tbody tr:hover {{
        background-color: #F8FAFC;
    }}

    table.bp-table .num {{
        text-align: right;
        font-variant-numeric: tabular-nums;
    }}

    table.bp-table .txt {{
        text-align: left;
    }}

    table.bp-table .strong-cell {{
        font-weight: 700;
        color: var(--bp-text-primary);
    }}

    /* Sidebar Compact Metrics */
    .bp-side-metric {{
        background-color: #F8FAFC;
        border: 1px solid var(--bp-border);
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.45rem;
    }}

    .bp-side-metric-lbl {{
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--bp-text-secondary);
    }}

    .bp-side-metric-val {{
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--bp-text-primary);
        font-variant-numeric: tabular-nums;
        margin-top: 0.1rem;
    }}

    /* Tabular numbers across Streamlit native metrics & dataframes */
    [data-testid="stMetricValue"],
    [data-testid="stDataFrame"] {{
        font-variant-numeric: tabular-nums !important;
    }}

    /* Glossary Cards (Kamus Istilah) */
    .bp-glossary-card {{
        background-color: var(--bp-bg-surface);
        border: 1px solid var(--bp-border);
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.85rem;
    }}

    .bp-glossary-top {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.5rem;
    }}

    .bp-glossary-term {{
        font-size: 1rem;
        font-weight: 700;
        color: var(--bp-text-primary);
        line-height: 1.3;
    }}

    .bp-glossary-desc {{
        font-size: 0.885rem;
        line-height: 1.6;
        color: #334155;
        margin-bottom: 0.65rem;
    }}

    .bp-glossary-ex {{
        background-color: #F8FAFC;
        border-left: 3px solid var(--bp-accent);
        padding: 0.5rem 0.75rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: var(--bp-text-secondary);
        font-variant-numeric: tabular-nums;
    }}

    /* Styled containers via border=True */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: var(--bp-bg-surface) !important;
        border: 1px solid var(--bp-border) !important;
        border-radius: 10px !important;
        box-shadow: none !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Melatih 4 model Regresi pada dataset Excel...")
def _get_cached_default_bundle(mtime: float) -> LandForecastBundle:
    _ = mtime
    return train_and_evaluate_models(DEFAULT_DATASET_PATH)


def get_default_bundle() -> LandForecastBundle:
    mtime = DEFAULT_DATASET_PATH.stat().st_mtime if DEFAULT_DATASET_PATH.exists() else 0.0
    return _get_cached_default_bundle(mtime)


def load_bundle_from_upload(uploaded_file) -> LandForecastBundle:
    return train_and_evaluate_models(uploaded_file)


def _apply_editorial_plotly_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    log_y: bool = False,
    height: int = 390,
) -> go.Figure:
    fig.update_layout(
        title={
            "text": f"<b>{title}</b>",
            "x": 0.0,
            "xanchor": "left",
            "y": 0.98,
            "yanchor": "top",
            "font": {"size": 14, "color": TOKENS["text_primary"], "family": "Google Sans, sans-serif"},
        },
        font={"family": "Google Sans, sans-serif", "size": 12, "color": TOKENS["text_secondary"]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin={"l": 72, "r": 20, "t": 96, "b": 56},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11.5, "color": TOKENS["text_secondary"]},
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": TOKENS["border_subtle"],
            "font": {"family": "Google Sans, sans-serif", "size": 12, "color": TOKENS["text_primary"]},
        },
        xaxis={
            "title": {"text": xaxis_title, "standoff": 12},
            "automargin": True,
            "showgrid": False,
            "linecolor": TOKENS["border_subtle"],
            "tickfont": {"color": TOKENS["text_secondary"]},
            "zeroline": False,
        },
        yaxis={
            "title": {"text": yaxis_title, "standoff": 14},
            "automargin": True,
            "type": "log" if log_y else "linear",
            "dtick": 1 if log_y else None,
            "showgrid": True,
            "gridcolor": TOKENS["gridline"],
            "gridwidth": 1,
            "zeroline": False,
            "tickfont": {"color": TOKENS["text_secondary"]},
        },
    )
    return fig


def _render_html_table(df: pd.DataFrame, numeric_cols: List[str], bold_cols: List[str] | None = None) -> None:
    bold_set = set(bold_cols or [])
    num_set = set(numeric_cols)

    headers_html = "".join(
        f'<th class="{"num" if col in num_set else "txt"}">{html.escape(str(col))}</th>'
        for col in df.columns
    )
    rows_html_parts = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            cls_list = ["num" if col in num_set else "txt"]
            if col in bold_set:
                cls_list.append("strong-cell")
            cells.append(f'<td class="{" ".join(cls_list)}">{html.escape(str(row[col]))}</td>')
        rows_html_parts.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="bp-table-wrap">'
        '<table class="bp-table">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(rows_html_parts)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _build_projection_excel_bytes(proj: Dict[str, object]) -> bytes:
    """Membuat file Excel (.xlsx) terformat rapi agar langsung terbaca kolom demi kolom."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Proyeksi_Harga_Tanah"

    kec = str(proj["kecamatan"])
    luas = float(proj["luas_tanah_m2"])
    buy_year = int(proj["buy_year"])
    macro: Dict[str, float] = proj["macro_scenario"]  # type: ignore[assignment]
    proj_df: pd.DataFrame = proj["projection_df"]  # type: ignore[assignment]
    comp_df: pd.DataFrame = proj["model_comparison_df"]  # type: ignore[assignment]

    title_font = Font(name="Calibri", size=13, bold=True, color="0F172A")
    sub_font = Font(name="Calibri", size=10, italic=True, color="475569")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    hdr_fill = PatternFill(start_color="0F5132", end_color="0F5132", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    body_font = Font(name="Calibri", size=10, color="0F172A")
    thin_side = Side(style="thin", color="CBD5E1")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws["A1"] = f"Laporan Proyeksi Nilai Tanah — {kec} ({luas:,.0f} m², Tahun Beli {buy_year})"
    ws["A1"].font = title_font
    ws["A2"] = (
        f"Modal Awal: Rp {float(proj['buy_total_juta']):,.2f} Juta "
        f"(Rp {float(proj['buy_price_m2_juta']):,.2f} Jt/m²) | "
        f"Inflasi: {macro['inflasi_persen']:.2f}%/thn | BI-Rate: {macro['bi_rate_persen']:.2f}% | "
        f"PDRB: {macro['pertumbuhan_pdrb_persen']:.2f}% | Penduduk: {macro['pertumbuhan_penduduk_persen']:.2f}% | "
        f"Infrastruktur: {macro['indeks_infrastruktur']:.2f}/10"
    )
    ws["A2"].font = sub_font

    def _write_styled_sheet(sheet, df_sheet: pd.DataFrame, start_row: int) -> None:
        for col_idx, col_name in enumerate(df_sheet.columns, start=1):
            c = sheet.cell(start_row, col_idx, str(col_name))
            c.font = hdr_font
            c.fill = hdr_fill
            c.border = cell_border
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.row_dimensions[start_row].height = 28

        for r_offset, (_, row) in enumerate(df_sheet.iterrows(), start=1):
            r_num = start_row + r_offset
            for col_idx, col_name in enumerate(df_sheet.columns, start=1):
                val = row[col_name]
                cell = sheet.cell(r_num, col_idx)
                if isinstance(val, (int, np.integer)):
                    cell.value = int(val)
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif isinstance(val, (float, np.floating)):
                    cell.value = float(val)
                    if "(x)" in col_name:
                        cell.number_format = '#,##0.00"x"'
                    elif "(%/thn)" in col_name:
                        cell.number_format = '0.00"%"'
                    else:
                        cell.number_format = "#,##0.00"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.value = str(val)
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                cell.font = body_font
                cell.border = cell_border
                if r_offset % 2 == 0:
                    cell.fill = zebra_fill
            sheet.row_dimensions[r_num].height = 21

        for col_idx, col_name in enumerate(df_sheet.columns, start=1):
            max_len = max(
                [len(str(col_name))]
                + [len(f"{v:,.2f}") if isinstance(v, (float, np.floating)) else len(str(v)) for v in df_sheet[col_name]]
            )
            sheet.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 13), 30)
        sheet.freeze_panes = sheet.cell(start_row + 1, 1)

    _write_styled_sheet(ws, proj_df, start_row=4)

    ws2 = wb.create_sheet("Perbandingan_4_Model")
    ws2["A1"] = f"Perbandingan Ekstrapolasi 4 Model Regresi — {kec} ({luas:,.0f} m², Juta Rp)"
    ws2["A1"].font = title_font
    _write_styled_sheet(ws2, comp_df, start_row=3)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def render_masthead(bundle: LandForecastBundle) -> None:
    audit = bundle.audit
    sample_pill_cls = "bp-pill-green" if audit["meets_min_100_samples"] else "bp-pill-warn"
    sample_label = (
        f"Validasi Data: {audit['clean_rows']} Sampel (Memenuhi Min. {MIN_TUBES_SAMPLES})"
        if audit["meets_min_100_samples"]
        else f"Validasi Data: {audit['clean_rows']} Sampel (< {MIN_TUBES_SAMPLES})"
    )

    st.markdown(
        f"""
        <div class="bp-masthead">
            <div>
                <h1 class="bp-masthead-title">BumiPrice</h1>
                <p class="bp-masthead-sub">
                    Analisis Pola Harga Tanah Bandung dan Proyeksi Investasi Jangka Panjang Berbasis Regresi
                </p>
            </div>
            <div class="bp-meta-strip">
                <span class="bp-pill bp-pill-neutral">Periode {audit['year_min']}–{audit['year_max']}</span>
                <span class="bp-pill bp-pill-neutral">{audit['kecamatan_count']} Kecamatan</span>
                <span class="bp-pill {sample_pill_cls}">{sample_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    # ------------------------------------------------------------------
    # SIDEBAR: SELURUH PARAMETER DATA, PEMBELIAN, & MAKROEKONOMI
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown('<div class="bp-sidebar-section" style="margin-top:0;">Sumber Dataset</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload Dataset Excel / CSV Baru (Opsional)",
            type=["xlsx", "xls", "csv"],
            help="Mendukung file Excel (.xlsx/.xls) maupun CSV dengan kolom minimal: tahun, kecamatan, harga_per_m2_juta.",
        )
        if uploaded is not None:
            try:
                bundle = load_bundle_from_upload(uploaded)
                st.success(f"Dataset kustom dimuat ({bundle.audit['clean_rows']} baris).")
            except Exception as exc:
                st.error(f"Gagal memuat dataset: {exc}")
                bundle = get_default_bundle()
        else:
            bundle = get_default_bundle()
            st.caption(
                f"Dataset aktif: {DEFAULT_DATASET_PATH.parent.name}/{DEFAULT_DATASET_PATH.name} ({bundle.audit['clean_rows']} sampel, "
                f"{bundle.audit['year_min']}–{bundle.audit['year_max']})."
            )

        st.markdown('<div class="bp-sidebar-section">Parameter Pembelian</div>', unsafe_allow_html=True)
        default_kec_idx = bundle.kecamatan_list.index("Dago") if "Dago" in bundle.kecamatan_list else 0
        kecamatan = st.selectbox("Kecamatan di Bandung", bundle.kecamatan_list, index=default_kec_idx, key="kecamatan_select")
        luas_m2 = st.number_input("Luas Tanah (m²)", min_value=10.0, max_value=50000.0, value=200.0, step=10.0, key="luas_tanah_input")
        buy_year = st.number_input(
            "Tahun Pembelian",
            min_value=int(bundle.base_year),
            max_value=2100,
            value=max(int(bundle.last_year), 2026),
            step=1,
            key="buy_year_input",
            help=f"Pilih tahun pembelian mulai dari {bundle.base_year} hingga 2100.",
        )

        preview = project_land_horizon(bundle, kecamatan, luas_m2, int(buy_year), horizons=[0])
        fair_m2 = float(preview["model_fair_price_m2_juta"])

        use_custom_price = st.checkbox("Gunakan Harga Penawaran Manual", value=False)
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
            st.caption(f"Estimasi wajar model ({int(buy_year)}): Rp {fair_m2:,.2f} Juta/m²")

        horizon_choices = [1, 3, 5, 10, 15, 20, 25, 30, 50, 75, 100, 150, 200]
        selected_horizons = st.multiselect(
            "Horizon Proyeksi (+Tahun)",
            options=horizon_choices,
            default=[5, 10, 25, 50, 100],
        )
        if not selected_horizons:
            selected_horizons = [5, 10, 25, 50, 100]

        st.markdown('<div class="bp-sidebar-section">Parameter Makro (Dataset)</div>', unsafe_allow_html=True)
        kec_macro = bundle.kecamatan_macro_defaults.get(kecamatan, bundle.macro_defaults)
        hist_inf = float(bundle.macro_historical_mean["inflasi_persen"])
        latest_inf = float(bundle.macro_latest["inflasi_persen"])
        latest_yr = int(bundle.last_year)

        calib_mode = st.radio(
            "Basis Kalibrasi Makro",
            options=[
                f"Historis {bundle.base_year}–{latest_yr} + Aktual {latest_yr}",
                f"Data Aktual Terkini ({latest_yr})",
            ],
            index=0,
            help="Seluruh parameter diambil langsung dari dataset historis BPS, Bank Indonesia, dan BPS Kota Bandung.",
        )

        base_inflasi = hist_inf if calib_mode.startswith("Historis") else latest_inf
        base_bi = float(kec_macro["bi_rate_persen"])
        base_pdrb = float(kec_macro["pertumbuhan_pdrb_persen"])
        base_pop = float(kec_macro["pertumbuhan_penduduk_persen"])
        base_infra = float(kec_macro["indeks_infrastruktur"])

        st.markdown(
            f"""
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">Inflasi Terkalibrasi ({bundle.base_year}–{latest_yr} / {latest_yr})</div>
                <div class="bp-side-metric-val">{base_inflasi:.2f}%/thn <span style="font-size:0.78rem; color:#64748B; font-weight:500;">(Aktual {latest_yr}: {latest_inf:.2f}%)</span></div>
            </div>
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">BI-Rate · PDRB · Penduduk ({latest_yr})</div>
                <div class="bp-side-metric-val">{base_bi:.2f}% · {base_pdrb:.2f}% · {base_pop:.2f}%</div>
            </div>
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">Indeks Infrastruktur {kecamatan} ({latest_yr})</div>
                <div class="bp-side-metric-val">{base_infra:.2f} / 10.00</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        use_custom_macro = st.checkbox("Simulasi Skenario Kustom (What-If)", value=False)
        if use_custom_macro:
            inflasi_pct = st.slider("Inflasi Tahunan (%/thn)", 0.5, 12.0, base_inflasi, 0.05)
            bi_rate_pct = st.slider("Suku Bunga BI-Rate (%)", 1.0, 12.0, base_bi, 0.25)
            pdrb_pct = st.slider("Pertumbuhan PDRB (%/thn)", -2.0, 10.0, base_pdrb, 0.1)
            pop_pct = st.slider("Pertumbuhan Penduduk (%/thn)", -1.0, 4.0, base_pop, 0.05)
            infra_score = st.slider("Indeks Infrastruktur (1–10)", 1.0, 10.0, base_infra, 0.1)
        else:
            inflasi_pct = base_inflasi
            bi_rate_pct = base_bi
            pdrb_pct = base_pdrb
            pop_pct = base_pop
            infra_score = base_infra

        st.markdown('<div class="bp-sidebar-section">Performa Model Utama</div>', unsafe_allow_html=True)
        res_main = bundle.results[MODEL_LOG_LINEAR]
        st.markdown(
            f"""
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">Unseen Test R²</div>
                <div class="bp-side-metric-val">{res_main['test_metrics']['R2']:.4f}</div>
            </div>
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">5-Fold CV R²</div>
                <div class="bp-side-metric-val">{res_main['cv_metrics']['cv_r2_mean']:.4f}</div>
            </div>
            <div class="bp-side-metric">
                <div class="bp-side-metric-lbl">Test RMSE</div>
                <div class="bp-side-metric-val">Rp {res_main['test_metrics']['RMSE']:.2f} Jt/m²</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    macro_overrides: Dict[str, float] = {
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

    render_masthead(bundle)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Simulasi Beli vs Masa Depan",
            "Validasi & Evaluasi Model Regresi",
            "Eksplorasi Dataset & Rumus Teori",
            "Kamus Istilah",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: MAIN CANVAS FOKUS 100% PADA OUTPUT ANALITIK
    # ------------------------------------------------------------------
    with tab1:
        last_row = proj_df.iloc[-1]
        h_max = int(last_row["Horizon (+Tahun)"])
        y_max = int(last_row["Tahun"])

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            st.markdown(
                f"""
                <div class="bp-kpi-card">
                    <div class="bp-kpi-label">Modal Beli ({int(buy_year)} · {luas_m2:,.0f} m²)</div>
                    <div class="bp-kpi-value">{format_rupiah_juta(float(proj['buy_total_juta']))}</div>
                    <div class="bp-kpi-foot">
                        <span class="bp-pill bp-pill-blue">{kecamatan}</span>
                        <span>Rp {proj['buy_price_m2_juta']:,.2f} Juta/m²</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="bp-kpi-card">
                    <div class="bp-kpi-label">Estimasi Nominal ({y_max} · +{h_max} Tahun)</div>
                    <div class="bp-kpi-value">{format_rupiah_juta(float(last_row['Total Nilai Nominal (Jt Rp)']))}</div>
                    <div class="bp-kpi-foot">
                        <span class="bp-pill bp-pill-green">+{last_row['Kelipatan Nominal (x)']:,.2f}x Lipat</span>
                        <span class="bp-pill bp-pill-green">CAGR {last_row['CAGR Nominal (%/thn)']:.2f}%/thn</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="bp-kpi-card">
                    <div class="bp-kpi-label">Daya Beli Riil Setara {int(buy_year)}</div>
                    <div class="bp-kpi-value">{format_rupiah_juta(float(last_row['Total Nilai Riil Daya Beli Kini (Jt Rp)']))}</div>
                    <div class="bp-kpi-foot">
                        <span class="bp-pill bp-pill-green">Riil {last_row['Kelipatan Riil (x)']:,.2f}x</span>
                        <span>Inflasi Data {inflasi_pct:.2f}%/thn</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        # Dual Interactive Plotly Charts inside Clean Surface Cards
        c_left, c_right = st.columns(2, gap="medium")

        hist_df = bundle.df_clean[bundle.df_clean["kecamatan"] == kecamatan].sort_values("tahun")
        hist_total = hist_df["harga_per_m2_juta"].to_numpy() * luas_m2
        hist_text = [format_rupiah_juta(float(v)) for v in hist_total]

        fut_years = proj_df["Tahun"].to_numpy()
        nom_vals = proj_df["Total Nilai Nominal (Jt Rp)"].to_numpy()
        real_vals = proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"].to_numpy()
        kons_vals = proj_df["Skenario Konservatif Total (Jt Rp)"].to_numpy()
        opt_vals = proj_df["Skenario Optimis Total (Jt Rp)"].to_numpy()

        with c_left:
            with st.container(border=True):
                fig_proj = go.Figure()
                # Pita skenario Konservatif - Optimis
                fig_proj.add_trace(
                    go.Scatter(
                        x=np.concatenate([fut_years, fut_years[::-1]]),
                        y=np.concatenate([opt_vals, kons_vals[::-1]]),
                        fill="toself",
                        fillcolor="rgba(15, 81, 50, 0.08)",
                        line={"color": "rgba(0,0,0,0)"},
                        hoverinfo="skip",
                        showlegend=True,
                        name="Rentang Konservatif–Optimis",
                    )
                )
                fig_proj.add_trace(
                    go.Scatter(
                        x=hist_df["tahun"],
                        y=hist_total,
                        mode="lines+markers",
                        name="Historis Aktual",
                        line={"color": TOKENS["accent_secondary"], "width": 2.2},
                        marker={"size": 5},
                        customdata=hist_text,
                        hovertemplate="<b>Tahun %{x}</b><br>Nilai Historis: %{customdata}<extra></extra>",
                    )
                )
                fig_proj.add_trace(
                    go.Scatter(
                        x=fut_years,
                        y=nom_vals,
                        mode="lines+markers",
                        name="Proyeksi Nominal",
                        line={"color": TOKENS["accent_primary"], "width": 2.8},
                        marker={"size": 6},
                        customdata=[format_rupiah_juta(float(v)) for v in nom_vals],
                        hovertemplate="<b>Tahun %{x}</b><br>Estimasi Nominal: %{customdata}<extra></extra>",
                    )
                )
                fig_proj.add_trace(
                    go.Scatter(
                        x=fut_years,
                        y=real_vals,
                        mode="lines+markers",
                        name=f"Daya Beli Setara {int(buy_year)}",
                        line={"color": "#475569", "width": 2.0, "dash": "dash"},
                        marker={"size": 5, "symbol": "square"},
                        customdata=[format_rupiah_juta(float(v)) for v in real_vals],
                        hovertemplate="<b>Tahun %{x}</b><br>Daya Beli Riil: %{customdata}<extra></extra>",
                    )
                )
                _apply_editorial_plotly_layout(
                    fig_proj,
                    title=f"Tren Historis & Proyeksi {kecamatan} ({luas_m2:,.0f} m²)",
                    xaxis_title="Tahun",
                    yaxis_title="Total Nilai (Juta Rp · Skala Log)",
                    log_y=True,
                    height=395,
                )
                st.plotly_chart(fig_proj, width="stretch", theme=None, config={"displayModeBar": False})

        with c_right:
            with st.container(border=True):
                fig_models = go.Figure()
                model_styles = {
                    MODEL_LOG_LINEAR: (TOKENS["accent_primary"], "solid", 2.8),
                    MODEL_MULTIPLE_LINEAR: (TOKENS["accent_secondary"], "dash", 2.2),
                    MODEL_SIMPLE_LINEAR: (TOKENS["accent_muted"], "dot", 2.0),
                    MODEL_POLY: (TOKENS["accent_amber"], "dashdot", 2.2),
                }
                for m_name in MODEL_ORDER:
                    color, dash_style, width = model_styles[m_name]
                    y_vals = np.maximum(1.0, comp_df[m_name].to_numpy())
                    fig_models.add_trace(
                        go.Scatter(
                            x=comp_df["Tahun"],
                            y=y_vals,
                            mode="lines+markers",
                            name=m_name,
                            line={"color": color, "dash": dash_style, "width": width},
                            marker={"size": 5},
                            customdata=[format_rupiah_juta(float(v)) for v in y_vals],
                            hovertemplate=f"<b>{html.escape(m_name)}</b><br>Tahun %{{x}}: %{{customdata}}<extra></extra>",
                        )
                    )
                _apply_editorial_plotly_layout(
                    fig_models,
                    title="Perbandingan Ekstrapolasi 4 Model Regresi",
                    xaxis_title="Tahun",
                    yaxis_title="Prediksi Total (Juta Rp · Skala Log)",
                    log_y=True,
                    height=395,
                )
                st.plotly_chart(fig_models, width="stretch", theme=None, config={"displayModeBar": False})

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        # Styled Comparison Table ("Tabel Perbandingan Tahun Beli vs Masa Depan")
        col_th, col_dl_xlsx, col_dl_csv = st.columns([2.6, 1.0, 0.9])
        with col_th:
            st.markdown('<div class="bp-section-title">Tabel Perbandingan Tahun Beli vs Masa Depan</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="bp-section-caption">Seluruh proyeksi dikalibrasi terhadap modal awal Rp {proj["buy_price_m2_juta"]:,.2f} Juta/m² pada tahun {int(buy_year)}.</div>',
                unsafe_allow_html=True,
            )

        display_tbl = pd.DataFrame(
            {
                "Horizon": [f"+{h} tahun" if h > 0 else "Tahun Beli (0)" for h in proj_df["Horizon (+Tahun)"]],
                "Tahun": [str(int(y)) for y in proj_df["Tahun"]],
                "Harga/m² Nominal": [format_rupiah_juta(v) for v in proj_df["Harga/m² Nominal (Jt Rp)"]],
                "Total Nominal": [format_rupiah_juta(v) for v in proj_df["Total Nilai Nominal (Jt Rp)"]],
                f"Daya Beli {int(buy_year)}": [format_rupiah_juta(v) for v in proj_df["Total Nilai Riil Daya Beli Kini (Jt Rp)"]],
                "Naik (Nom)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Nominal (x)"]],
                "Naik (Riil)": [f"{v:,.2f}x" for v in proj_df["Kelipatan Riil (x)"]],
                "CAGR Nominal": [f"{v:.2f}%/thn" for v in proj_df["CAGR Nominal (%/thn)"]],
            }
        )
        _render_html_table(
            display_tbl,
            numeric_cols=[
                "Tahun",
                "Harga/m² Nominal",
                "Total Nominal",
                f"Daya Beli {int(buy_year)}",
                "Naik (Nom)",
                "Naik (Riil)",
                "CAGR Nominal",
            ],
            bold_cols=["Horizon", "Total Nominal"],
        )

        slug_kec = kecamatan.lower().replace(" ", "_")
        with col_dl_xlsx:
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh Excel (.xlsx)",
                data=_build_projection_excel_bytes(proj),
                file_name=f"proyeksi_{slug_kec}_{int(buy_year)}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with col_dl_csv:
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh CSV (.csv)",
                data=proj_df.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name=f"proyeksi_{slug_kec}_{int(buy_year)}.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 2: VALIDASI & EVALUASI 4 MODEL REGRESI
    # ------------------------------------------------------------------
    with tab2:
        st.markdown('<div class="bp-section-title">Evaluasi Generalisasi 4 Model Regresi</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="bp-section-caption">'
            f'Split kronologis: Data Training {len(bundle.train_df)} baris ({bundle.train_df["tahun"].min()}–{bundle.train_df["tahun"].max()}) '
            f'vs Unseen Test {len(bundle.test_df)} baris ({bundle.test_df["tahun"].min()}–{bundle.test_df["tahun"].max()}).'
            f'</div>',
            unsafe_allow_html=True,
        )

        cv_col = [c for c in bundle.comparison_df.columns if "CV R2" in c][0]
        eval_display = bundle.comparison_df.copy()
        for col_fmt in ["Train R2", cv_col, "Test R2", "Test MSE", "Test RMSE (Jt/m²)", "Test MAE (Jt/m²)"]:
            eval_display[col_fmt] = eval_display[col_fmt].map(lambda x: f"{float(x):.4f}")

        _render_html_table(
            eval_display,
            numeric_cols=["Train R2", cv_col, "Test R2", "Test MSE", "Test RMSE (Jt/m²)", "Test MAE (Jt/m²)"],
            bold_cols=["Model Regresi", "Test R2"],
        )

        y_true = bundle.test_df["harga_per_m2_juta"].to_numpy()
        y_pred = bundle.results[MODEL_LOG_LINEAR]["y_test_pred"]
        residuals = y_true - y_pred
        test_labels = [f"{r['kecamatan']} ({int(r['tahun'])})" for _, r in bundle.test_df.iterrows()]

        with st.container(border=True):
            fig_r2 = go.Figure()
            short_names = ["Log-Linear (Utama)", "Linier Sederhana", "Linier Berganda (OLS)", "Polinomial (Deg 2)"]
            fig_r2.add_trace(
                go.Bar(
                    name="Train R²",
                    x=short_names,
                    y=bundle.comparison_df["Train R2"],
                    marker_color=TOKENS["text_primary"],
                    hovertemplate="<b>%{x}</b><br>Train R²: %{y:.4f}<extra></extra>",
                )
            )
            fig_r2.add_trace(
                go.Bar(
                    name="5-Fold CV R²",
                    x=short_names,
                    y=bundle.comparison_df[cv_col],
                    marker_color=TOKENS["accent_primary"],
                    hovertemplate="<b>%{x}</b><br>5-Fold CV R²: %{y:.4f}<extra></extra>",
                )
            )
            fig_r2.add_trace(
                go.Bar(
                    name="Unseen Test R²",
                    x=short_names,
                    y=bundle.comparison_df["Test R2"],
                    marker_color=TOKENS["accent_secondary"],
                    hovertemplate="<b>%{x}</b><br>Unseen Test R²: %{y:.4f}<extra></extra>",
                )
            )
            fig_r2.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            _apply_editorial_plotly_layout(
                fig_r2,
                title="Perbandingan Skor R² (Train, 5-Fold Cross-Validation, & Unseen Test)",
                xaxis_title="Model Regresi",
                yaxis_title="Skor R²",
                log_y=False,
                height=360,
            )
            fig_r2.update_yaxes(range=[-0.15, 1.12], zeroline=True, zerolinecolor=TOKENS["border_subtle"])
            st.plotly_chart(fig_r2, width="stretch", theme=None, config={"displayModeBar": False})

        v_left, v_right = st.columns(2, gap="medium")
        min_v = float(min(y_true.min(), y_pred.min())) * 0.9
        max_v = float(max(y_true.max(), y_pred.max())) * 1.05

        with v_left:
            with st.container(border=True):
                fig_avp = go.Figure()
                fig_avp.add_trace(
                    go.Scatter(
                        x=[min_v, max_v],
                        y=[min_v, max_v],
                        mode="lines",
                        name="Garis Ideal (y = ŷ)",
                        line={"color": TOKENS["accent_primary"], "dash": "dash", "width": 1.8},
                        hoverinfo="skip",
                    )
                )
                fig_avp.add_trace(
                    go.Scatter(
                        x=y_true,
                        y=y_pred,
                        mode="markers",
                        name="Unseen Test Samples",
                        marker={"color": TOKENS["accent_secondary"], "size": 8, "line": {"color": "#FFFFFF", "width": 1}},
                        text=test_labels,
                        hovertemplate="<b>%{text}</b><br>Aktual: Rp %{x:.2f} Jt/m²<br>Prediksi: Rp %{y:.2f} Jt/m²<extra></extra>",
                    )
                )
                _apply_editorial_plotly_layout(
                    fig_avp,
                    title="Actual vs Predicted (Unseen Test Years)",
                    xaxis_title="Harga Aktual (Juta Rp/m²)",
                    yaxis_title="Harga Prediksi (Juta Rp/m²)",
                    log_y=False,
                    height=355,
                )
                st.plotly_chart(fig_avp, width="stretch", theme=None, config={"displayModeBar": False})

        with v_right:
            with st.container(border=True):
                fig_res = go.Figure()
                fig_res.add_hline(y=0.0, line_dash="dash", line_color=TOKENS["text_secondary"], line_width=1.4)
                fig_res.add_trace(
                    go.Scatter(
                        x=y_pred,
                        y=residuals,
                        mode="markers",
                        name="Residual Galat",
                        marker={"color": TOKENS["accent_primary"], "size": 8, "line": {"color": "#FFFFFF", "width": 1}},
                        text=test_labels,
                        hovertemplate="<b>%{text}</b><br>Prediksi: Rp %{x:.2f} Jt/m²<br>Residual: %{y:+.2f} Jt/m²<extra></extra>",
                    )
                )
                _apply_editorial_plotly_layout(
                    fig_res,
                    title="Residual Plot Model Utama",
                    xaxis_title="Harga Prediksi (Juta Rp/m²)",
                    yaxis_title="Residual (Aktual − Prediksi)",
                    log_y=False,
                    height=355,
                )
                st.plotly_chart(fig_res, width="stretch", theme=None, config={"displayModeBar": False})

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2, gap="medium")
        with b1:
            st.markdown('<div class="bp-section-title">Laju Pertumbuhan Riil per Kecamatan</div>', unsafe_allow_html=True)
            cagr_df = pd.DataFrame(
                [
                    {"Kecamatan": k, "CAGR Riil (%/thn)": f"{v:+.3f}%"}
                    for k, v in sorted(bundle.kecamatan_real_cagr.items(), key=lambda kv: kv[1], reverse=True)
                ]
            )
            _render_html_table(cagr_df, numeric_cols=["CAGR Riil (%/thn)"], bold_cols=["Kecamatan"])

        with b2:
            st.markdown('<div class="bp-section-title">Bobot Kontribusi Faktor Makroekonomi</div>', unsafe_allow_html=True)
            macro_tbl = bundle.factor_coefficients_df.copy()
            macro_tbl["Efek Harga per +1 Satuan (%)"] = macro_tbl["Efek Harga per +1 Satuan (%)"].map(lambda x: f"{float(x):+.3f}%")
            macro_tbl["Efek Log-Riil per +1 Satuan"] = macro_tbl["Efek Log-Riil per +1 Satuan"].map(lambda x: f"{float(x):+.5f}")
            macro_tbl["Bobot Terstandarisasi"] = macro_tbl["Bobot Terstandarisasi"].map(lambda x: f"{float(x):+.4f}")
            _render_html_table(
                macro_tbl,
                numeric_cols=["Efek Log-Riil per +1 Satuan", "Efek Harga per +1 Satuan (%)", "Bobot Terstandarisasi"],
                bold_cols=["Faktor"],
            )

    # ------------------------------------------------------------------
    # TAB 3: EKSPLORASI DATASET & RUMUS TEORI
    # ------------------------------------------------------------------
    with tab3:
        st.markdown('<div class="bp-section-title">Ringkasan Audit Dataset Historis</div>', unsafe_allow_html=True)
        a1, a2, a3, a4 = st.columns(4, gap="medium")
        audit_cards = [
            ("Jumlah Sampel Bersih", f"{bundle.audit['clean_rows']:,}"),
            ("Rentang Tahun", f"{bundle.audit['year_min']}–{bundle.audit['year_max']}"),
            ("Jumlah Kecamatan", f"{bundle.audit['kecamatan_count']}"),
            ("Baris Invalid Dibuang", f"{bundle.audit['dropped_invalid_rows']}"),
        ]
        for col_obj, (lbl, val) in zip([a1, a2, a3, a4], audit_cards):
            with col_obj:
                st.markdown(
                    f"""
                    <div class="bp-kpi-card">
                        <div class="bp-kpi-label">{lbl}</div>
                        <div class="bp-kpi-value" style="font-size:1.45rem; margin-bottom:0;">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        pivot_df = bundle.df_clean.pivot(index="tahun", columns="kecamatan", values="harga_per_m2_juta")

        palette = [
            "#0F5132", "#0284C7", "#0F172A", "#0D9488", "#2563EB",
            "#475569", "#D97706", "#059669", "#0369A1", "#64748B",
        ]
        with st.container(border=True):
            fig_hist = go.Figure()
            for idx_c, col_name in enumerate(pivot_df.columns):
                vals = pivot_df[col_name]
                fig_hist.add_trace(
                    go.Scatter(
                        x=pivot_df.index,
                        y=vals,
                        mode="lines+markers",
                        name=col_name,
                        line={"color": palette[idx_c % len(palette)], "width": 2.0},
                        marker={"size": 4.5},
                        hovertemplate=f"<b>{html.escape(col_name)}</b> (%{{x}}): Rp %{{y:,.2f}} Jt/m²<extra></extra>",
                    )
                )
            _apply_editorial_plotly_layout(
                fig_hist,
                title="Pergerakan Harga Tanah Historis per Kecamatan (Juta Rp / m²)",
                xaxis_title="Tahun",
                yaxis_title="Harga Tanah (Juta Rp/m²)",
                log_y=False,
                height=420,
            )
            st.plotly_chart(fig_hist, width="stretch", theme=None, config={"displayModeBar": False})

        with st.expander("Lihat Data Mentah Lengkap & Unduh CSV"):
            st.dataframe(bundle.df_clean, width="stretch", hide_index=True)
            st.download_button(
                "Unduh Dataset Bersih (CSV)",
                data=bundle.df_clean.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name="bandung_land_historical_clean.csv",
                mime="text/csv",
            )

        with st.container(border=True):
            st.markdown('<div class="bp-section-title">Landasan Matematis Model Utama</div>', unsafe_allow_html=True)
            st.latex(r"I_t = \prod_{\tau = t_0 + 1}^{t} \left(1 + \frac{\pi_\tau}{100}\right), \qquad P^{\text{riil}}_t = \frac{P^{\text{nominal}}_t}{I_t}")
            st.latex(r"\ln\left(\hat{P}^{\text{riil}}_{t,k}\right) = \beta_0 + \beta_k + (\gamma_0 + \gamma_k)(t - t_0) + \sum_{j} \theta_j (x_{j,t} - \bar{x}_{j,k})")
            st.latex(r"\hat{P}^{\text{nominal}}_{T_{\text{beli}} + h} = \hat{P}^{\text{riil}}_{T_{\text{beli}} + h} \times I_{T_{\text{last}}} \cdot \left(1 + \frac{\pi_{\text{asumsi}}}{100}\right)^{T_{\text{beli}} + h - T_{\text{last}}}")

    # ------------------------------------------------------------------
    # TAB 4: KAMUS ISTILAH (BANK KATA UNTUK PENGGUNA AWAM)
    # ------------------------------------------------------------------
    with tab4:
        st.markdown('<div class="bp-section-title">Bank Kata & Kamus Istilah</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bp-section-caption">'
            'Penjelasan sederhana untuk istilah keuangan, ekonomi makro, properti, dan kecerdasan buatan yang tampil di aplikasi.'
            '</div>',
            unsafe_allow_html=True,
        )

        g_buy_str = format_rupiah_juta(float(proj["buy_total_juta"]))
        g_nom_str = format_rupiah_juta(float(last_row["Total Nilai Nominal (Jt Rp)"]))
        g_real_str = format_rupiah_juta(float(last_row["Total Nilai Riil Daya Beli Kini (Jt Rp)"]))
        g_cagr_str = f"{float(last_row['CAGR Nominal (%/thn)']):.2f}".replace(".", ",")
        g_mult_nom_str = f"{float(last_row['Kelipatan Nominal (x)']):,.2f}".replace(".", ",")
        g_mult_real_str = f"{float(last_row['Kelipatan Riil (x)']):,.2f}".replace(".", ",")
        g_real_gain_pct = (float(last_row["Kelipatan Riil (x)"]) - 1.0) * 100.0
        g_tr_min = int(bundle.train_df["tahun"].min())
        g_tr_max = int(bundle.train_df["tahun"].max())
        g_te_min = int(bundle.test_df["tahun"].min())
        g_te_max = int(bundle.test_df["tahun"].max())
        g_slr_mse = bundle.results[MODEL_SIMPLE_LINEAR]["test_metrics"]["MSE"]
        g_r2 = res_main["test_metrics"]["R2"]
        g_rmse = res_main["test_metrics"]["RMSE"]
        g_mae = res_main["test_metrics"]["MAE"]
        g_mse = res_main["test_metrics"]["MSE"]
        g_cv_r2 = res_main["cv_metrics"]["cv_r2_mean"]
        g_bi_lat = float(bundle.macro_latest["bi_rate_persen"])
        g_pdrb_lat = float(bundle.macro_latest["pertumbuhan_pdrb_persen"])

        glossary_items = [
            {
                "term": "CAGR (Compound Annual Growth Rate)",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Laju pertumbuhan rata-rata per tahun secara majemuk (bunga berbunga) dari tahun pembelian hingga tahun target. "
                    "Berbeda dengan rata-rata biasa, CAGR memperhitungkan bahwa kenaikan tahun berikutnya dihitung dari nilai yang sudah naik di tahun sebelumnya."
                ),
                "example": f"Jika modal {g_buy_str} pada {int(buy_year)} menjadi {g_nom_str} pada {y_max} (+{h_max} tahun), maka CAGR nominalnya adalah {g_cagr_str}%/tahun.",
            },
            {
                "term": "Nilai Nominal (Harga Masa Depan)",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Angka harga dalam Rupiah yang tertera langsung di tahun masa depan tanpa dikurangi efek inflasi. "
                    "Nilai ini menggambarkan jumlah uang yang tertulis di kuitansi atau sertifikat jual beli pada tahun tersebut."
                ),
                "example": f"Tanah seharga {g_buy_str} di tahun {int(buy_year)} bisa berharga {g_nom_str} secara nominal pada tahun {y_max}.",
            },
            {
                "term": "Daya Beli Riil (Nilai Riil Setara Tahun Beli)",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Perkiraan nilai aset masa depan setelah pengaruh inflasi dikeluarkan, sehingga menunjukkan nilainya jika disetarakan dengan daya beli uang pada tahun pembelian. "
                    "Metrik ini penting agar Anda tidak terkecoh oleh angka nominal besar padahal harga barang lain juga ikut naik."
                ),
                "example": f"{g_nom_str} di tahun {y_max} setara dengan daya beli {g_real_str} pada tahun {int(buy_year)} (tumbuh riil {g_mult_real_str}x di atas inflasi).",
            },
            {
                "term": "Kelipatan Nominal (x) vs Kelipatan Riil (x)",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Menunjukkan berapa kali lipat nilai uang Anda berkembang dibanding modal awal. "
                    "Kelipatan Nominal menghitung jumlah Rupiahnya saja, sedangkan Kelipatan Riil mengukur peningkatan kekayaan bersih di atas laju inflasi."
                ),
                "example": f"{g_mult_nom_str}x nominal berarti nilai Rupiah bertambah secara nominal, sedangkan {g_mult_real_str}x riil berarti daya beli riil bertambah {g_real_gain_pct:,.1f}%.",
            },
            {
                "term": "Inflasi Tahunan (YoY — Year-on-Year)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Persentase kenaikan harga barang dan jasa secara umum dalam periode satu tahun dibandingkan bulan yang sama tahun sebelumnya. "
                    "Inflasi membuat daya beli uang tunai menyusut tiap tahun, sedangkan aset fisik seperti tanah cenderung menyesuaikan naik."
                ),
                "example": f"Data resmi BPS pada dataset mencatat inflasi {latest_yr} sebesar {latest_inf:.2f}% dan rata-rata majemuk {bundle.base_year}–{latest_yr} sebesar {hist_inf:.2f}%/tahun.",
            },
            {
                "term": "Horizon Proyeksi (+Tahun)",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Jarak waktu ke depan dari tahun pembelian yang ingin dibandingkan dalam tabel dan grafik simulasi."
                ),
                "example": f"Jika Tahun Pembelian adalah {int(buy_year)}, maka horizon +{h_max} tahun berarti memproyeksikan nilai tanah pada tahun {y_max}.",
            },
            {
                "term": "Skenario Konservatif vs Optimis",
                "category": "Keuangan & Investasi",
                "desc": (
                    "Batas bawah dan batas atas proyeksi jika kondisi pasar bergerak 1,2% lebih lambat (konservatif) atau 1,2% lebih cepat (optimis) setiap tahun dibanding tren dasar. "
                    "Tujuannya memberi gambaran rentang ketidakpastian investasi jangka panjang."
                ),
                "example": "Area arsiran tipis pada grafik proyeksi menunjukkan rentang antara skenario konservatif hingga optimis.",
            },
            {
                "term": "BI-Rate (Suku Bunga Acuan Bank Indonesia)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Suku bunga acuan yang ditetapkan Bank Indonesia sebagai pedoman perbankan. "
                    "Kenaikan BI-Rate biasanya diikuti kenaikan bunga KPR sehingga dapat memengaruhi minat beli properti."
                ),
                "example": f"Pada akhir {latest_yr}, BI-Rate pada dataset berada di posisi {g_bi_lat:.2f}%.",
            },
            {
                "term": "PDRB ADHK (Pertumbuhan Ekonomi Daerah)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Produk Domestik Regional Bruto Atas Dasar Harga Konstan, yaitu ukuran laju pertumbuhan ekonomi suatu kota/daerah setelah faktor inflasi dikeluarkan. "
                    "Pertumbuhan PDRB yang sehat menandakan aktivitas bisnis dan daya beli masyarakat meningkat."
                ),
                "example": f"Pertumbuhan ekonomi Kota Bandung menurut BPS tercatat {g_pdrb_lat:.2f}% pada {latest_yr} (dibanding saat pandemi 2020 sebesar -2,28%).",
            },
            {
                "term": "IHPR & SHPR (Indeks Harga Properti Bank Indonesia)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Indeks Harga Properti Residensial (IHPR) adalah angka indeks dari Survei Harga Properti Residensial (SHPR) Bank Indonesia yang memantau kenaikan harga rumah primer di kota besar termasuk Bandung dengan tahun dasar 2018 = 100."
                ),
                "example": "IHPR Bandung bergerak dari 100,00 pada 2018 menjadi 109,91 pada 2024 dan 110,82 pada 2025.",
            },
            {
                "term": "Backcasting Harga Historis",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Metode menghitung mundur perkiraan harga tanah di tahun-tahun lampau menggunakan patokan harga pasar terbaru dan perbandingan nilai indeks resmi (IHPR) dari tahun ke tahun."
                ),
                "example": "Harga Dago tahun 2010 dihitung dari harga acuan 2024 (Rp 10,50 Jt/m²) dikalikan rasio IHPR 2010 terhadap IHPR 2024.",
            },
            {
                "term": "NJOP (Nilai Jual Objek Pajak)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Harga rata-rata yang ditetapkan pemerintah daerah (Bapenda) sebagai dasar perhitungan Pajak Bumi dan Bangunan (PBB). "
                    "Biasanya lebih rendah dari harga jual pasar, namun sering menjadi patokan dasar penilaian properti."
                ),
                "example": "NJOP Kecamatan Lengkong berkisar Rp 6–18 Juta/m², dipakai sebagai acuan awal sebelum melihat harga iklan pasar.",
            },
            {
                "term": "Indeks Infrastruktur (Skala 1–10)",
                "category": "Makroekonomi & Properti",
                "desc": (
                    "Skor penilaian ketersediaan akses jalan utama, gerbang tol, stasiun kereta/transportasi publik, kampus, dan pusat bisnis pada suatu kecamatan. "
                    "Skor lebih tinggi umumnya berasosiasi dengan nilai tanah yang lebih tinggi."
                ),
                "example": "Skor berkisar 1,0–10,0; bila kolom ini dikosongkan pada dataset Datafix, pipeline otomatis memakai nilai netral 8,50 agar model tetap stabil.",
            },
            {
                "term": "R² (Koefisien Determinasi)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Angka antara 0 hingga 1 (atau 0%–100%) yang menunjukkan seberapa baik model menjelaskan variasi naik-turunnya harga tanah sebenarnya. "
                    "Semakin mendekati 1,00 berarti prediksi model semakin cocok dengan pola data asli."
                ),
                "example": f"Test R² = {g_r2:.4f} artinya sekitar {g_r2 * 100:.1f}% variasi harga tanah pada data uji berhasil dijelaskan oleh model utama.",
            },
            {
                "term": "RMSE & MAE (Ukuran Kesalahan Prediksi)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Dua metrik untuk mengukur rata-rata melesetnya tebakan harga model dalam satuan Juta Rp/m². "
                    "MAE menghitung rata-rata selisih langsung, sedangkan RMSE memberi hukuman lebih besar bila ada prediksi yang meleset jauh."
                ),
                "example": f"Test RMSE = {g_rmse:.2f} Jt/m² dan MAE = {g_mae:.2f} Jt/m² berarti rata-rata selisih prediksi model pada data uji berada di kisaran tersebut.",
            },
            {
                "term": "MSE (Mean Squared Error)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Rata-rata dari kuadrat selisih antara harga asli dan prediksi model. "
                    "Semakin kecil nilai MSE (mendekati 0), semakin akurat model tersebut."
                ),
                "example": f"Model utama memiliki Test MSE {g_mse:.4f}, jauh lebih kecil dibanding Regresi Linier Sederhana ({g_slr_mse:.4f}).",
            },
            {
                "term": "Data Training vs Unseen Test Data",
                "category": "Model AI & Statistik",
                "desc": (
                    f"Pembagian data berdasarkan urutan waktu: model belajar pola dari data tahun lama (Training, {g_tr_min}–{g_tr_max}), "
                    f"lalu diuji pada data tahun terbaru yang belum pernah dilihatnya (Unseen Test, {g_te_min}–{g_te_max}) agar hasil akurasi jujur."
                ),
                "example": "Jika model hanya diuji pada data yang sudah dihafalnya saat latihan, akurasinya tampak tinggi padahal belum tentu akurat di masa depan.",
            },
            {
                "term": "5-Fold Cross-Validation (5-Fold CV)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Cara menguji kestabilan model dengan membagi data latihan menjadi 5 bagian sama besar, lalu melatih dan menguji model 5 kali secara bergantian pada bagian yang berbeda."
                ),
                "example": f"Skor 5-Fold CV R² sebesar {g_cv_r2:.4f} menandakan performa model konsisten di seluruh potongan data.",
            },
            {
                "term": "Good Fit, Underfitting, & Overfitting",
                "category": "Model AI & Statistik",
                "desc": (
                    "Status kesehatan model AI. Good Fit berarti model akurat dan stabil di data baru; Underfitting berarti model terlalu kaku/sederhana hingga gagal menangkap pola; "
                    "Overfitting berarti model terlalu menghafal lekukan data lama sehingga melenceng saat dipakai memprediksi data baru."
                ),
                "example": "Regresi Linier Sederhana mengalami Underfitting (R² negatif), sedangkan Polinomial Deg 2 berindikasi Overfitting.",
            },
            {
                "term": "Regresi Log-Linear (Model Utama)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Teknik regresi yang mengubah harga riil ke skala logaritma terlebih dahulu agar pertumbuhan yang bersifat eksponensial (berlipat tiap tahun) bisa dipelajari secara stabil oleh garis regresi."
                ),
                "example": "Cocok untuk proyeksi ratusan tahun karena tidak langsung meledak atau berbalik turun seperti kurva Polinomial derajat 2.",
            },
            {
                "term": "Residual (Galat Prediksi)",
                "category": "Model AI & Statistik",
                "desc": (
                    "Selisih antara harga asli di data uji dengan harga hasil prediksi model (Aktual dikurangi Prediksi). "
                    "Pada Residual Plot, titik yang dekat dengan garis nol berarti tebakannya sangat akurat."
                ),
                "example": "Jika harga asli Rp 10,50 Jt/m² dan prediksi Rp 11,00 Jt/m², maka residualnya adalah -0,50 Jt/m².",
            },
        ]

        g_col1, g_col2 = st.columns([2.2, 1.0], gap="medium")
        with g_col1:
            search_q = st.text_input(
                "Cari istilah atau kata kunci",
                placeholder="Ketik misalnya: CAGR, inflasi, nominal, RMSE, overfitting...",
                key="glossary_search",
            ).strip().lower()
        with g_col2:
            categories = ["Semua Kategori", "Keuangan & Investasi", "Makroekonomi & Properti", "Model AI & Statistik"]
            selected_cat = st.selectbox("Filter Kategori", categories, key="glossary_category")

        filtered_terms = [
            item
            for item in glossary_items
            if (selected_cat == "Semua Kategori" or item["category"] == selected_cat)
            and (
                not search_q
                or search_q in item["term"].lower()
                or search_q in item["desc"].lower()
                or search_q in item["example"].lower()
                or search_q in item["category"].lower()
            )
        ]

        st.markdown(
            f'<div style="margin: 0.25rem 0 0.85rem 0;"><span class="bp-pill bp-pill-neutral">'
            f'Menampilkan {len(filtered_terms)} dari {len(glossary_items)} istilah'
            f'</span></div>',
            unsafe_allow_html=True,
        )

        if not filtered_terms:
            st.info("Tidak ada istilah yang cocok dengan kata kunci pencarian Anda. Coba kata lain atau pilih 'Semua Kategori'.")
        else:
            cat_badge_map = {
                "Keuangan & Investasi": "bp-pill-green",
                "Makroekonomi & Properti": "bp-pill-blue",
                "Model AI & Statistik": "bp-pill-neutral",
            }
            col_a, col_b = st.columns(2, gap="medium")
            for idx_t, item in enumerate(filtered_terms):
                target_col = col_a if idx_t % 2 == 0 else col_b
                badge_cls = cat_badge_map.get(item["category"], "bp-pill-neutral")
                card_html = (
                    '<div class="bp-glossary-card">'
                    '<div class="bp-glossary-top">'
                    f'<div class="bp-glossary-term">{html.escape(item["term"])}</div>'
                    f'<span class="bp-pill {badge_cls}">{html.escape(item["category"])}</span>'
                    '</div>'
                    f'<div class="bp-glossary-desc">{html.escape(item["desc"])}</div>'
                    f'<div class="bp-glossary-ex"><b>Contoh:</b> {html.escape(item["example"])}</div>'
                    '</div>'
                )
                with target_col:
                    st.markdown(card_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
