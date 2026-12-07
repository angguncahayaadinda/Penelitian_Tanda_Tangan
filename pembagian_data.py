from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
FILE_HOG = BASE_DIR / "hasil_ekstraksi_128" / "hasil_ekstraksi_hog_128.xlsx"
SHEET_HOG = "Hasil Ekstraksi HOG"
FOLDER_DATASET_ASLI = BASE_DIR / "dataset_ttd"
FOLDER_PEMBAGIAN_FOTO = BASE_DIR / "dataset_pembagian"
FOLDER_OUTPUT = BASE_DIR / "hasil_pembagian_data"
FILE_MANIFEST = FOLDER_OUTPUT / "indeks_train_test.csv"
FILE_EXCEL = FOLDER_OUTPUT / "pembagian_data_80_20.xlsx"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def baca_dataset_hog():
    if not FILE_HOG.exists():
        raise FileNotFoundError(f"File HOG tidak ditemukan: {FILE_HOG}")

    df = pd.read_excel(FILE_HOG, sheet_name=SHEET_HOG)
    df.columns = df.columns.astype(str).str.strip()

    if "pemilik" not in df.columns:
        raise ValueError("Kolom 'pemilik' harus tersedia pada sheet HOG.")
    if "nama_gambar" not in df.columns:
        raise ValueError("Kolom 'nama_gambar' harus tersedia pada sheet HOG.")

    y = df["pemilik"].astype(str).str.strip().reset_index(drop=True)
    nama = df["nama_gambar"].astype(str).reset_index(drop=True)

    kolom = [c for c in df.columns if str(c).lower().startswith("hog_")]
    hasil = df[kolom].apply(pd.to_numeric, errors="coerce")
    if hasil.isna().any().any():
        raise ValueError("Terdapat nilai fitur HOG kosong/bukan angka.")
    X = hasil.to_numpy(dtype=np.float64)

    if X.shape[1] != 8100:
        raise ValueError(f"Jumlah fitur terbaca {X.shape[1]}, seharusnya 8100.")
    if len(X) != 175:
        print(f"PERINGATAN: ditemukan {len(X)} gambar, bukan 175.")

    metadata = pd.DataFrame({
        "indeks": np.arange(len(X)),
        "pemilik": y,
        "nama_gambar": nama
    })
    return X, y.to_numpy(), metadata


def salin_foto_pembagian(manifest):
    """Salin foto asli ke folder dataset_pembagian/data_latih dan data_uji per pemilik."""
    if not FOLDER_DATASET_ASLI.exists():
        print(f"PERINGATAN: folder dataset asli tidak ditemukan: {FOLDER_DATASET_ASLI}")
        return 0, 0

    if FOLDER_PEMBAGIAN_FOTO.exists():
        shutil.rmtree(FOLDER_PEMBAGIAN_FOTO)

    jumlah_latih = 0
    jumlah_uji = 0
    for _, baris in manifest.iterrows():
        pemilik = str(baris["pemilik"])
        bagian = str(baris["bagian"])
        stem = Path(str(baris["nama_gambar"])).stem
        folder_pemilik_asli = FOLDER_DATASET_ASLI / pemilik

        kandidat = [
            p for p in folder_pemilik_asli.iterdir()
            if p.is_file() and p.stem == stem
        ] if folder_pemilik_asli.exists() else []

        if not kandidat:
            print(f"PERINGATAN: foto asli tidak ditemukan untuk {pemilik}/{baris['nama_gambar']}")
            continue

        folder_tujuan = FOLDER_PEMBAGIAN_FOTO / bagian / pemilik
        folder_tujuan.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kandidat[0], folder_tujuan / kandidat[0].name)

        if bagian == "data_latih":
            jumlah_latih += 1
        else:
            jumlah_uji += 1

    return jumlah_latih, jumlah_uji


def main():
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    X, y, metadata = baca_dataset_hog()

    indeks = np.arange(len(y))
    idx_latih, idx_uji = train_test_split(
        indeks,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    manifest = metadata.copy()
    manifest["bagian"] = "data_latih"
    manifest.loc[idx_uji, "bagian"] = "data_uji"
    manifest.to_csv(FILE_MANIFEST, index=False, encoding="utf-8-sig")

    data_latih = manifest[manifest["bagian"] == "data_latih"].copy()
    data_uji = manifest[manifest["bagian"] == "data_uji"].copy()
    ringkasan = pd.crosstab(manifest["pemilik"], manifest["bagian"])
    ringkasan["total"] = ringkasan.sum(axis=1)
    ringkasan.loc["TOTAL"] = ringkasan.sum(axis=0)

    with pd.ExcelWriter(FILE_EXCEL, engine="openpyxl") as writer:
        ringkasan.to_excel(writer, sheet_name="Ringkasan")
        data_latih.to_excel(writer, sheet_name="Data Latih", index=False)
        data_uji.to_excel(writer, sheet_name="Data Uji", index=False)

    salin_latih, salin_uji = salin_foto_pembagian(manifest)

    print("PEMBAGIAN DATA SELESAI")
    print(f"Total gambar : {len(X)}")
    print(f"Data latih   : {len(idx_latih)}")
    print(f"Data uji     : {len(idx_uji)}")
    print("Pembagian per pemilik:")
    print(ringkasan)
    print(f"\nManifest CSV : {FILE_MANIFEST}")
    print(f"Excel        : {FILE_EXCEL}")
    print(f"Folder foto  : {FOLDER_PEMBAGIAN_FOTO} (latih: {salin_latih}, uji: {salin_uji})")


if __name__ == "__main__":
    main()
