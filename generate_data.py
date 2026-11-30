"""Generator dataset realistis properti (tanah & rumah) di Bandung untuk BumiPrice.

Menghasilkan file CSV pada ``data/bandung_property.csv`` (default 250 baris,
minimal 150 baris) dengan 6 kolom standar kuliah Pengenalan Pola:
- kecamatan
- luas_tanah (m2)
- luas_bangunan (m2, 0 jika tanah kosong)
- kamar_tidur (integer, 0 jika tanah kosong)
- kamar_mandi (integer, 0 jika tanah kosong)
- harga_juta (target kontinu dalam Juta Rupiah)

File CSV yang dihasilkan mudah diganti dengan dataset asli dari Kaggle/lapangan
selama mempertahankan keenam nama kolom tersebut.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "bandung_property.csv"

# Profil realistis 8 kecamatan Bandung (satuan: Juta Rupiah)
KECAMATAN_PROFILES: Dict[str, Dict[str, float]] = {
    "Dago": {"land_rate_jt": 13.5, "build_rate_jt": 6.5, "loc_premium_jt": 320.0, "weight": 0.12},
    "Setiabudi": {"land_rate_jt": 12.0, "build_rate_jt": 6.0, "loc_premium_jt": 250.0, "weight": 0.12},
    "Lengkong": {"land_rate_jt": 11.5, "build_rate_jt": 5.8, "loc_premium_jt": 220.0, "weight": 0.12},
    "Buah Batu": {"land_rate_jt": 8.5, "build_rate_jt": 5.2, "loc_premium_jt": 120.0, "weight": 0.14},
    "Antapani": {"land_rate_jt": 8.0, "build_rate_jt": 5.0, "loc_premium_jt": 100.0, "weight": 0.14},
    "Arcamanik": {"land_rate_jt": 7.0, "build_rate_jt": 4.8, "loc_premium_jt": 75.0, "weight": 0.12},
    "Bojongsoang": {"land_rate_jt": 5.5, "build_rate_jt": 4.5, "loc_premium_jt": 40.0, "weight": 0.12},
    "Cibiru": {"land_rate_jt": 4.8, "build_rate_jt": 4.2, "loc_premium_jt": 20.0, "weight": 0.12},
}


def generate_bandung_dataset(n_rows: int = 250, seed: int = 42) -> pd.DataFrame:
    """Membuat DataFrame sintetis realistis properti Bandung dalam satuan Juta Rupiah."""
    if n_rows < 150:
        raise ValueError("Jumlah sampel minimal adalah 150 baris.")

    rng = np.random.default_rng(seed)
    kecamatan_list = list(KECAMATAN_PROFILES.keys())
    weights = np.array([KECAMATAN_PROFILES[k]["weight"] for k in kecamatan_list], dtype=float)
    weights /= weights.sum()

    rows = []
    for _ in range(n_rows):
        kec = str(rng.choice(kecamatan_list, p=weights))
        prof = KECAMATAN_PROFILES[kec]

        # ~25% tanah kosong (luas_bangunan = 0, kamar_tidur = 0, kamar_mandi = 0)
        is_tanah_kosong = bool(rng.random() < 0.25)

        if is_tanah_kosong:
            luas_tanah = int(np.clip(round(rng.lognormal(mean=np.log(195), sigma=0.42)), 80, 520))
            luas_bangunan = 0
            kamar_tidur = 0
            kamar_mandi = 0
        else:
            luas_tanah = int(np.clip(round(rng.lognormal(mean=np.log(145), sigma=0.38)), 60, 420))
            ratio = float(rng.uniform(0.55, 1.35))
            luas_bangunan = int(np.clip(round(luas_tanah * ratio), 36, 400))

            # Kamar tidur & kamar mandi berkorelasi wajar dengan luas bangunan
            kt_raw = 1.5 + (luas_bangunan / 72.0) + rng.normal(0.0, 0.45)
            kamar_tidur = int(np.clip(round(kt_raw), 2, 6))

            km_raw = 0.6 + 0.65 * kamar_tidur + rng.normal(0.0, 0.35)
            kamar_mandi = int(np.clip(round(km_raw), 1, min(kamar_tidur, 5)))

        # Komponen harga dalam Juta Rupiah:
        # 1) Nilai dasar tanah + efek diminishing marginal lembut pada kavling sangat luas
        land_val = (luas_tanah * prof["land_rate_jt"]) - (0.0022 * (luas_tanah ** 2))
        land_val = max(land_val, luas_tanah * prof["land_rate_jt"] * 0.70)

        # 2) Nilai bangunan + sinergi ringan luas_tanah x luas_bangunan + nilai kamar
        if luas_bangunan > 0:
            build_val = (
                luas_bangunan * prof["build_rate_jt"]
                + 0.0030 * (luas_tanah * luas_bangunan)
                + kamar_tidur * 45.0
                + kamar_mandi * 25.0
                + 70.0
            )
        else:
            build_val = 0.0

        base_price_jt = prof["loc_premium_jt"] + land_val + build_val

        # Derau pasar realistis (~7%)
        noise_factor = float(np.clip(rng.normal(1.0, 0.07), 0.80, 1.24))
        harga_juta = int(max(250, round((base_price_jt * noise_factor) / 5.0) * 5))

        rows.append(
            {
                "kecamatan": kec,
                "luas_tanah": luas_tanah,
                "luas_bangunan": luas_bangunan,
                "kamar_tidur": kamar_tidur,
                "kamar_mandi": kamar_mandi,
                "harga_juta": harga_juta,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dataset realistis properti Bandung untuk BumiPrice."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=250,
        help="Jumlah sampel baris dataset (default: 250, minimal: 150).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed untuk reprodusibilitas (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path output CSV (default: {DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args()

    out_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_bandung_dataset(n_rows=args.rows, seed=args.seed)
    df.to_csv(out_path, index=False)

    print(f"[BumiPrice] Dataset berhasil disimpan ke: {out_path}")
    print(f"[BumiPrice] Jumlah baris: {len(df)} | Kolom: {list(df.columns)}")
    print(f"[BumiPrice] Missing values: {int(df.isna().sum().sum())}")
    print("\nRata-rata Harga per Kecamatan (Juta Rp):")
    print(
        df.groupby("kecamatan")["harga_juta"]
        .agg(["count", "min", "median", "mean", "max"])
        .sort_values("mean", ascending=False)
        .round(1)
    )


if __name__ == "__main__":
    main()
