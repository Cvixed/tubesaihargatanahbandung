"""Modul Narasi Analitis untuk BumiPrice (OpenAI Responses API + Fallback Deterministik).

PRINSIP AKADEMIK KETAT:
- Prediksi harga inti (`POST /predict`) 100% menggunakan model regresi Scikit-Learn
  yang deterministik (Multiple Linear, Polynomial Degree 2, Ridge L2).
- Modul ini TIDAK PERNAH memprediksi atau mengubah nilai harga.
- Modul ini hanya menyusun narasi interpretatif berbahasa Indonesia yang terikat
  (grounded) pada output prediksi regresi, benchmark kecamatan, perbandingan 3 model,
  serta kontribusi fitur yang sudah dihitung oleh Scikit-Learn.

Integrasi OpenAI mengikuti standar resmi OpenAI Responses API:
- Endpoint: POST https://api.openai.com/v1/responses
- Structured Output via `text.format` (`type: "json_schema"`, `strict: true`)
- Konfigurasi melalui environment variable:
  - `OPENAI_API_KEY` (opsional; bila kosong langsung memakai mesin deterministik)
  - `OPENAI_MODEL` (opsional; default `gpt-4.1-mini`)
  - `OPENAI_BASE_URL` (opsional; default `https://api.openai.com/v1`)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger("bumiprice.explainer")

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DETERMINISTIC_ENGINE_ID = "deterministic-academic-engine-v1"

SYSTEM_INSTRUCTIONS = (
    "Anda adalah analis valuasi properti dan akademisi Machine Learning untuk sistem BumiPrice "
    "(Prediksi Harga Tanah & Rumah di Bandung). "
    "Tugas Anda HANYA menarasikan dan menginterpretasikan hasil prediksi regresi Scikit-Learn "
    "yang sudah dihitung dan diberikan dalam JSON masukan.\n"
    "Aturan ketat:\n"
    "1. JANGAN mengubah, mengarang, atau menghitung ulang angka prediksi harga.\n"
    "2. Semua angka Rupiah, persentase, R², MAE, MAPE, dan kontribusi fitur HARUS konsisten "
    "dengan data masukan.\n"
    "3. Gunakan bahasa Indonesia yang formal, jernih, ringkas, dan bernuansa akademik.\n"
    "4. Kembalikan respons strictly sesuai JSON schema yang diminta."
)

RESPONSES_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "narrative_summary": {
            "type": "string",
            "description": (
                "Ringkasan analitis 2-3 kalimat dalam bahasa Indonesia yang menjelaskan estimasi "
                "harga model regresi aktif, posisi terhadap benchmark kecamatan, dan profil properti."
            ),
        },
        "bullet_insights": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Daftar 4-5 poin wawasan data-grounded mencakup benchmark kecamatan, faktor pendorong "
                "positif, faktor penekan/penyesuai, serta rentang ketidakpastian ±MAE."
            ),
        },
        "model_comparison_note": {
            "type": "string",
            "description": (
                "Catatan 1-2 kalimat membandingkan estimasi ketiga model regresi "
                "(Multiple Linear, Polynomial Degree 2, dan Ridge L2) beserta tingkat konsensusnya."
            ),
        },
    },
    "required": ["narrative_summary", "bullet_insights", "model_comparison_note"],
    "additionalProperties": False,
}


def is_openai_configured() -> bool:
    """Memeriksa apakah OPENAI_API_KEY tersedia pada environment."""
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def format_rupiah(value: float, signed: bool = False) -> str:
    """Memformat angka Rupiah ke format ringkas Indonesia (Miliar / Juta / Rp)."""
    abs_val = abs(float(value))
    prefix = ""
    if signed:
        prefix = "+" if value > 0 else ("-" if value < 0 else "")
    elif value < 0:
        prefix = "-"

    if abs_val >= 1_000_000_000:
        formatted = f"{abs_val / 1_000_000_000:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return f"{prefix}Rp {formatted} Miliar"
    if abs_val >= 1_000_000:
        formatted = f"{abs_val / 1_000_000:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return f"{prefix}Rp {formatted} Juta"
    formatted = f"{abs_val:,.0f}".replace(",", ".")
    return f"{prefix}Rp {formatted}"


def build_deterministic_narrative(
    prediction: Dict[str, Any],
    focus_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Menghasilkan narasi akademik deterministik yang 100% grounded pada hasil regresi."""
    prop = prediction["input"]
    active = prediction["active_model"]
    pred_rp = float(prediction["predicted_price_rp"])
    conf = prediction["confidence_range_rp"]
    price_per_m2 = float(prediction["price_per_m2_tanah_rp"])
    benchmark = prediction.get("kecamatan_benchmark")
    comparisons: List[Dict[str, Any]] = prediction.get("model_comparisons", [])
    contributions: List[Dict[str, Any]] = prediction.get("explanation", {}).get("top_contributions", [])
    warning_msg: Optional[str] = prediction.get("warning")

    kecamatan = prop["kecamatan"]
    tipe = prop["tipe_properti"]
    sertifikat = prop["sertifikat"]
    lt = float(prop["luas_tanah_m2"])
    lb = float(prop["luas_bangunan_m2"])
    kt = int(prop["kamar_tidur"])
    km = int(prop["kamar_mandi"])

    # Deskripsi profil properti
    if tipe == "Tanah":
        profile_desc = f"Tanah kavling seluas {lt:g} m² berstatus {sertifikat} di Kecamatan {kecamatan}"
    else:
        profile_desc = (
            f"Rumah di Kecamatan {kecamatan} (LT {lt:g} m², LB {lb:g} m², "
            f"{kt} KT/{km} KM, sertifikat {sertifikat})"
        )

    # Perbandingan dengan benchmark kecamatan
    benchmark_clause = ""
    benchmark_bullet = ""
    if benchmark:
        avg_kec = float(benchmark["avg_price_rp"])
        med_kec = float(benchmark["median_price_rp"])
        avg_m2_kec = float(benchmark["avg_price_per_m2_rp"])
        sample_count = int(benchmark["count"])

        diff_pct = ((pred_rp - avg_kec) / avg_kec * 100.0) if avg_kec > 0 else 0.0
        diff_m2_pct = ((price_per_m2 - avg_m2_kec) / avg_m2_kec * 100.0) if avg_m2_kec > 0 else 0.0

        if diff_pct >= 5.0:
            pos_label = f"{diff_pct:.1f}% di atas rata-rata pasar"
        elif diff_pct <= -5.0:
            pos_label = f"{abs(diff_pct):.1f}% di bawah rata-rata pasar"
        else:
            pos_label = f"sejalan ({diff_pct:+.1f}%) dengan rata-rata pasar"

        benchmark_clause = (
            f" Nilai ini berada {pos_label} Kecamatan {kecamatan} "
            f"(rata-rata {format_rupiah(avg_kec)} dari {sample_count} sampel data)."
        )
        benchmark_bullet = (
            f"Posisi vs Benchmark {kecamatan}: Estimasi {format_rupiah(pred_rp)} "
            f"({format_rupiah(price_per_m2)}/m² tanah) dibandingkan rata-rata kecamatan "
            f"{format_rupiah(avg_kec)} (median {format_rupiah(med_kec)}; rata-rata "
            f"{format_rupiah(avg_m2_kec)}/m², selisih {diff_m2_pct:+.1f}%/m²)."
        )
    else:
        benchmark_bullet = (
            f"Nilai per Meter Persegi: Estimasi setara {format_rupiah(price_per_m2)}/m² tanah "
            f"untuk properti di Kecamatan {kecamatan}."
        )

    narrative_summary = (
        f"Berdasarkan model regresi deterministik {active['display_name']} "
        f"(Test R² = {active['test_r2']:.4f}, MAPE = {active['test_mape_pct']:.2f}%), "
        f"{profile_desc} diestimasi bernilai {format_rupiah(pred_rp)} dengan rentang "
        f"kepercayaan ±MAE antara {format_rupiah(conf['low_rp'])} hingga {format_rupiah(conf['high_rp'])}."
        f"{benchmark_clause}"
    )

    # Kontribusi positif & negatif teratas
    positives = [c for c in contributions if float(c["impact_rp"]) > 0]
    negatives = [c for c in contributions if float(c["impact_rp"]) < 0]

    positives.sort(key=lambda c: float(c["impact_rp"]), reverse=True)
    negatives.sort(key=lambda c: float(c["impact_rp"]))

    if positives:
        top_pos_text = ", ".join(
            f"{c['label']} ({format_rupiah(float(c['impact_rp']), signed=True)})"
            for c in positives[:3]
        )
        pos_bullet = f"Faktor Pendorong Harga Utama: {top_pos_text} memberikan kontribusi kenaikan terbesar terhadap estimasi."
    else:
        pos_bullet = (
            "Faktor Pendorong Harga Utama: Estimasi lebih banyak bertumpu pada nilai dasar (intercept) "
            f"model sebesar {format_rupiah(float(prediction['explanation']['intercept_rp']))}."
        )

    if negatives:
        top_neg_text = ", ".join(
            f"{c['label']} ({format_rupiah(float(c['impact_rp']), signed=True)})"
            for c in negatives[:3]
        )
        neg_bullet = (
            f"Faktor Penyesuai/Penekan Harga: {top_neg_text} menahan atau menurunkan valuasi "
            "relatif terhadap rata-rata seluruh wilayah Bandung."
        )
    else:
        neg_bullet = (
            "Faktor Penyesuai/Penekan Harga: Tidak terdapat fitur dominan berkontribusi negatif "
            "pada kombinasi atribut properti ini."
        )

    legal_note = (
        "Status kepemilikan SHM memberikan premi kepastian hukum dibandingkan HGB pada model regresi Bandung."
        if sertifikat == "SHM"
        else "Status sertifikat HGB cenderung memiliki valuasi lebih rendah dibanding SHM pada spesifikasi setara."
    )

    uncertainty_bullet = (
        f"Akurasi & Rentang Ketidakpastian: Margin error historis (Test MAE) model {active['display_name']} "
        f"adalah ±{format_rupiah(conf['margin_mae_rp'])}, sehingga rentang wajar negosiasi berada di "
        f"{format_rupiah(conf['low_rp'])} – {format_rupiah(conf['high_rp'])}. {legal_note}"
    )

    bullet_insights: List[str] = [
        benchmark_bullet,
        pos_bullet,
        neg_bullet,
        uncertainty_bullet,
    ]

    if warning_msg:
        bullet_insights.append(f"Catatan Ekstrapolasi Data: {warning_msg}")

    if focus_question:
        bullet_insights.append(
            f"Konteks Pertanyaan Pengguna (\"{focus_question}\"): Seluruh interpretasi di atas "
            f"diturunkan langsung dari koefisien model {active['display_name']} tanpa modifikasi nilai prediksi."
        )

    # Catatan perbandingan 3 model regresi
    if comparisons:
        preds = [float(m["predicted_price_rp"]) for m in comparisons]
        min_p, max_p = min(preds), max(preds)
        spread_rp = max_p - min_p
        spread_pct = (spread_rp / pred_rp * 100.0) if pred_rp > 0 else 0.0

        detail_parts = [
            f"{m['short_name']}: {format_rupiah(float(m['predicted_price_rp']))} (R²={m['test_r2']:.4f})"
            for m in comparisons
        ]
        consensus_label = (
            "konsensus sangat konsisten"
            if spread_pct <= 5.0
            else ("konsensus cukup stabil" if spread_pct <= 12.0 else "perbedaan cukup terasa akibat efek non-linear/interaksi fitur")
        )
        best_model = next((m for m in comparisons if m.get("is_best")), comparisons[0])
        model_comparison_note = (
            f"Ketiga model regresi menunjukkan {consensus_label} dengan rentang selisih "
            f"{format_rupiah(spread_rp)} ({spread_pct:.1f}%) — "
            + "; ".join(detail_parts)
            + f". Model {best_model['display_name']} tetap menjadi acuan utama karena memiliki Test R² tertinggi ({best_model['test_r2']:.4f})."
        )
    else:
        model_comparison_note = (
            f"Estimasi dihitung menggunakan model regresi deterministik {active['display_name']}."
        )

    return {
        "narrative_summary": narrative_summary,
        "bullet_insights": bullet_insights,
        "model_comparison_note": model_comparison_note,
        "source": "deterministic_academic_engine",
        "model_used_for_narrative": DETERMINISTIC_ENGINE_ID,
    }


def _extract_responses_output_text(response_json: Dict[str, Any]) -> Optional[str]:
    """Mengekstrak teks keluaran dari payload JSON OpenAI Responses API secara aman."""
    # Dukungan apabila response menyediakan field convenience `output_text`
    direct_text = response_json.get("output_text")
    if isinstance(direct_text, str) and direct_text.strip():
        return direct_text.strip()

    # Format standar REST API /v1/responses: output[*].content[*].text
    output_items = response_json.get("output")
    if not isinstance(output_items, list):
        return None

    chunks: List[str] = []
    for item in output_items:
        if not isinstance(item, dict):
            continue
        contents = item.get("content")
        if not isinstance(contents, list):
            continue
        for part in contents:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            text_val = part.get("text")
            if part_type in ("output_text", "text") and isinstance(text_val, str):
                chunks.append(text_val)

    combined = "".join(chunks).strip()
    return combined or None


def _build_grounded_prompt(prediction: Dict[str, Any], focus_question: Optional[str]) -> str:
    """Menyusun prompt masukan ringkas & terstruktur berisi angka grounded Scikit-Learn."""
    grounded_context = {
        "input_properti": prediction["input"],
        "model_aktif": prediction["active_model"],
        "estimasi_harga_rp": prediction["predicted_price_rp"],
        "rentang_kepercayaan_mae_rp": prediction["confidence_range_rp"],
        "harga_per_m2_tanah_rp": prediction["price_per_m2_tanah_rp"],
        "benchmark_kecamatan": prediction.get("kecamatan_benchmark"),
        "perbandingan_3_model": prediction.get("model_comparisons", []),
        "kontribusi_fitur_teratas": prediction.get("explanation", {}).get("top_contributions", [])[:6],
        "intercept_rp": prediction.get("explanation", {}).get("intercept_rp"),
        "peringatan_ekstrapolasi": prediction.get("warning"),
    }

    prompt_lines = [
        "Berikut adalah hasil prediksi deterministik dari model regresi Scikit-Learn BumiPrice:",
        json.dumps(grounded_context, ensure_ascii=False),
        "",
        "Susun analisis naratif berbahasa Indonesia yang:",
        "- Menjelaskan hasil estimasi harga & rentang ±MAE,",
        "- Membandingkan dengan benchmark kecamatan (rata-rata & harga/m²),",
        "- Menyoroti kontribusi fitur positif & negatif teratas,",
        "- Membandingkan konsensus ketiga model regresi (Multiple Linear, Polynomial Degree 2, Ridge L2).",
    ]
    if focus_question:
        prompt_lines.append(f"- Jawab juga fokus pertanyaan pengguna secara ringkas: {focus_question}")

    return "\n".join(prompt_lines)


def generate_prediction_explanation(
    prediction: Dict[str, Any],
    focus_question: Optional[str] = None,
    timeout_seconds: float = 8.0,
) -> Dict[str, Any]:
    """Menghasilkan narasi analitis untuk prediksi regresi.

    Menggunakan OpenAI Responses API (`POST /v1/responses`) ketika `OPENAI_API_KEY`
    dikonfigurasi; jika tidak tersedia atau gagal terhubung, otomatis fallback ke
    mesin akademik deterministik (`source="deterministic_academic_engine"`).
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return build_deterministic_narrative(prediction, focus_question=focus_question)

    model_name = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    endpoint_url = f"{base_url}/responses"

    request_body: Dict[str, Any] = {
        "model": model_name,
        "store": False,
        "max_output_tokens": 650,
        "instructions": SYSTEM_INSTRUCTIONS,
        "input": _build_grounded_prompt(prediction, focus_question=focus_question),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "bumiprice_regression_narrative",
                "strict": True,
                "schema": RESPONSES_JSON_SCHEMA,
            }
        },
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=4.0)) as client:
            response = client.post(endpoint_url, headers=headers, json=request_body)
            response.raise_for_status()
            resp_json = response.json()

        raw_text = _extract_responses_output_text(resp_json)
        if not raw_text:
            raise ValueError("Respons OpenAI tidak memuat konten output_text.")

        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Payload JSON dari OpenAI harus berupa objek JSON.")

        raw_summary = parsed.get("narrative_summary")
        raw_note = parsed.get("model_comparison_note")
        raw_bullets = parsed.get("bullet_insights")
        if not isinstance(raw_summary, str) or not isinstance(raw_note, str):
            raise ValueError("Field narasi dari OpenAI harus berupa string.")
        if not isinstance(raw_bullets, list):
            raise ValueError("Field 'bullet_insights' dari OpenAI harus berupa list.")

        narrative_summary = raw_summary.strip()
        model_comparison_note = raw_note.strip()
        bullet_insights = [
            item.strip() for item in raw_bullets if isinstance(item, str) and item.strip()
        ]

        if not narrative_summary or not bullet_insights or not model_comparison_note:
            raise ValueError("Payload JSON dari OpenAI tidak lengkap.")

        resolved_model = str(resp_json.get("model") or model_name)
        logger.info(
            "Berhasil menghasilkan narasi analitis via OpenAI Responses API (model=%s).",
            resolved_model,
        )
        return {
            "narrative_summary": narrative_summary,
            "bullet_insights": bullet_insights[:6],
            "model_comparison_note": model_comparison_note,
            "source": "openai_responses_api",
            "model_used_for_narrative": resolved_model,
        }
    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        json.JSONDecodeError,
    ) as exc:
        logger.warning(
            "OpenAI Responses API tidak dapat digunakan (%s); fallback ke deterministic_academic_engine.",
            type(exc).__name__,
        )
        return build_deterministic_narrative(prediction, focus_question=focus_question)
