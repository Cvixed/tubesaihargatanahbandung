"""Generator dataset realistis properti (tanah & rumah) di Kota/Kabupaten Bandung.

Menghasilkan file CSV dengan minimal 300 baris (default 500 baris) pada
``data/bandung_property.csv`` untuk kebutuhan pelatihan dan evaluasi model
regresi pada proyek BumiPrice.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "bandung_property.csv"

# Profil harga realistis per kecamatan di Bandung (rupiah per m2 dan premi lokasi)
KECAMATAN_PROFILES: Dict[str, Dict[str, float]] = {
    "Dago": {"land_rate": 14_500_000, "build_rate": 6_800_000, "location_premium": 380_000_000, "weight": 0.09},
    "Cidadap": {"land_rate": 13_500_000, "build_rate": 6_500_000, "location_premium": 320_000_000, "weight": 0.07},
    "Setiabudi": {"land_rate": 12_500_000, "build_rate": 6_200_000, "location_premium": 260_000_000, "weight": 0.08},
    "Lengkong": {"land_rate": 12_000_000, "build_rate": 6_000_000, "location_premium": 240_000_000, "weight": 0.08},
    "Cibeunying": {"land_rate": 11_200_000, "build_rate": 5_800_000, "location_premium": 200_000_000, "weight": 0.08},
    "Sukajadi": {"land_rate": 10_800_000, "build_rate": 5_800_000, "location_premium": 185_000_000, "weight": 0.08},
    "Cicendo": {"land_rate": 10_200_000, "build_rate": 5_600_000, "location_premium": 150_000_000, "weight": 0.07},
    "Buah Batu": {"land_rate": 8_500_000, "build_rate": 5_300_000, "location_premium": 110_000_000, "weight": 0.11},
    "Antapani": {"land_rate": 8_000_000, "build_rate": 5_200_000, "location_premium": 95_000_000, "weight": 0.11},
    "Arcamanik": {"land_rate": 7_000_000, "build_rate": 5_000_000, "location_premium": 70_000_000, "weight": 0.08},
    "Gedebage": {"land_rate": 6_500_000, "build_rate": 5_000_000, "location_premium": 55_000_000, "weight": 0.07},
    "Bojongsoang": {"land_rate": 5_200_000, "build_rate": 4_700_000, "location_premium": 30_000_000, "weight": 0.08},
}


def generate_bandung_property_dataset(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Menghasilkan DataFrame sintetis namun realistis untuk properti di Bandung.

    Args:
        n_rows: Jumlah sampel baris yang akan dibuat (minimal 300 disarankan).
        seed: Random seed untuk reprodusibilitas eksperimen.

    Returns:
        DataFrame dengan 8 kolom standar BumiPrice.
    """
    if n_rows < 100:
        raise ValueError("Jumlah sampel minimal adalah 100 baris.")

    rng = np.random.default_rng(seed)
    kecamatan_names = list(KECAMATAN_PROFILES.keys())
    weights = np.array([KECAMATAN_PROFILES[k]["weight"] for k in kecamatan_names], dtype=float)
    weights /= weights.sum()

    records = []
    for _ in range(n_rows):
        kecamatan = str(rng.choice(kecamatan_names, p=weights))
        profile = KECAMATAN_PROFILES[kecamatan]

        tipe_properti = "Rumah" if rng.random() < 0.75 else "Tanah"
        sertifikat = "SHM" if rng.random() < 0.76 else "HGB"

        if tipe_properti == "Tanah":
            # Ukuran kavling tanah umumnya 80 - 650 m2 (condong ke kanan / log-normal)
            raw_land = rng.lognormal(mean=np.log(210), sigma=0.45)
            luas_tanah = int(np.clip(round(raw_land), 80, 650))
            luas_bangunan = 0
            kamar_tidur = 0
            kamar_mandi = 0
        else:
            raw_land = rng.lognormal(mean=np.log(145), sigma=0.40)
            luas_tanah = int(np.clip(round(raw_land), 60, 450))

            # Rasio luas bangunan terhadap luas tanah (1 hingga 2+ lantai)
            build_ratio = float(rng.uniform(0.55, 1.45))
            luas_bangunan = int(np.clip(round(luas_tanah * build_ratio), 36, 480))

            # Jumlah kamar tidur berkorelasi dengan luas bangunan
            base_kt = 1.6 + (luas_bangunan / 72.0) + rng.normal(0.0, 0.45)
            kamar_tidur = int(np.clip(round(base_kt), 2, 6))

            # Jumlah kamar mandi berkorelasi dengan kamar tidur
            base_km = 0.7 + 0.65 * kamar_tidur + rng.normal(0.0, 0.35)
            kamar_mandi = int(np.clip(round(base_km), 1, min(kamar_tidur, 5)))

        # Komponen harga dasar tanah + efek diminishing marginal pada kavling sangat luas
        land_rate = profile["land_rate"]
        build_rate = profile["build_rate"]
        location_premium = profile["location_premium"]

        land_value = (luas_tanah * land_rate) - (2_200.0 * (luas_tanah ** 2))
        land_value = max(land_value, luas_tanah * land_rate * 0.65)

        if tipe_properti == "Rumah":
            # Sinergi luas tanah x luas bangunan untuk rumah mewah & nilai kamar
            building_value = (
                luas_bangunan * build_rate
                + 3_200.0 * (luas_tanah * luas_bangunan)
                + kamar_tidur * 45_000_000
                + kamar_mandi * 28_000_000
            )
            type_offset = 95_000_000
        else:
            building_value = 0.0
            type_offset = 0.0

        base_price = location_premium + land_value + building_value + type_offset

        # Premi legalitas SHM vs HGB
        if sertifikat == "SHM":
            base_price = base_price * 1.05 + 120_000_000

        # Derau pasar realistis (~7.5%)
        noise_factor = float(np.clip(rng.normal(1.0, 0.075), 0.78, 1.26))
        final_price = base_price * noise_factor
        final_price_rp = int(max(250_000_000, round(final_price / 1_000_000) * 1_000_000))

        records.append(
            {
                "kecamatan": kecamatan,
                "luas_tanah_m2": luas_tanah,
                "luas_bangunan_m2": luas_bangunan,
                "kamar_tidur": kamar_tidur,
                "kamar_mandi": kamar_mandi,
                "sertifikat": sertifikat,
                "tipe_properti": tipe_properti,
                "harga_rp": final_price_rp,
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dataset realistis properti Bandung untuk BumiPrice."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Jumlah baris sampel yang dihasilkan (default: 500, minimal: 100).",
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
        help=f"Lokasi output CSV (default: {DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args()

    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_bandung_property_dataset(n_rows=args.rows, seed=args.seed)
    df.to_csv(output_path, index=False)

    print(f"[BumiPrice] Dataset berhasil dibuat: {output_path}")
    print(f"[BumiPrice] Jumlah baris: {len(df)}, Kolom: {list(df.columns)}")
    print(f"[BumiPrice] Missing values total: {int(df.isna().sum().sum())}")
    print("\nRingkasan Harga per Tipe Properti (Rp):")
    print(df.groupby("tipe_properti")["harga_rp"].agg(["count", "min", "median", "mean", "max"]))


if __name__ == "__main__":
    main()
