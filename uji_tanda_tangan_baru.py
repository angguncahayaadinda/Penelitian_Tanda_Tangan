
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

# ==========================================
# 1. PENGATURAN
# ==========================================

FOLDER_PROYEK = Path(__file__).resolve().parent

FILE_EXCEL = (
    FOLDER_PROYEK
    / "hasil_ekstraksi_128"
    / "hasil_ekstraksi_hog_128.xlsx"
)
SHEET_HOG = "Hasil Ekstraksi HOG"

UKURAN_GAMBAR = (128, 128)
JUMLAH_FITUR = 8100
VARIANSI_PCA = 0.95

# ==========================================
# 2. MEMBACA DATASET HOG
# ==========================================

def cari_kolom_pemilik(data):
    nama_dikenali = {
        "pemilik",
        "nama_pemilik",
        "label",
        "kelas",
        "class",
        "owner"
    }

    for kolom in data.columns:
        nama = str(kolom).strip().lower().replace(" ", "_")
        if nama in nama_dikenali:
            return kolom

    return None


def ambil_fitur(data):
    kolom_fitur = [
        kolom for kolom in data.columns
        if str(kolom).lower().startswith("hog_")
    ]

    if not kolom_fitur:
        raise ValueError(
            "Kolom fitur berawalan 'hog_' tidak ditemukan pada file Excel."
        )

    fitur = data[kolom_fitur].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if fitur.isna().any().any():
        raise ValueError(
            "Ada nilai kosong atau bukan angka pada fitur HOG."
        )

    return fitur.to_numpy(dtype=np.float64)


def muat_dataset():
    if not FILE_EXCEL.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan:\n{FILE_EXCEL}"
        )

    df = pd.read_excel(
        FILE_EXCEL,
        sheet_name=SHEET_HOG
    )

    df.columns = df.columns.astype(str).str.strip()

    label_kolom = cari_kolom_pemilik(df)

    if label_kolom is None:
        raise ValueError(
            "Kolom pemilik tidak ditemukan pada file Excel."
        )

    y = df[label_kolom].astype(str).str.strip()
    X = ambil_fitur(df)

    if X.shape[1] != JUMLAH_FITUR:
        raise ValueError(
            f"Jumlah fitur dataset adalah {X.shape[1]}, "
            f"seharusnya {JUMLAH_FITUR}."
        )

    return X, y


# ==========================================
# 3. MEMILIH GAMBAR BARU
# ==========================================

def pilih_gambar():
    root = tk.Tk()
    root.withdraw()

    try:
        root.attributes("-topmost", True)

        file_gambar = filedialog.askopenfilename(
            title="Pilih gambar tanda tangan baru",
            filetypes=[
                ("Gambar", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("Semua file", "*.*")
            ]
        )
    finally:
        root.destroy()

    if not file_gambar:
        return None

    return Path(file_gambar)


def termasuk_folder_dataset(lokasi_gambar):
    path_gambar = lokasi_gambar.resolve()
    folder_dataset = (
        FOLDER_PROYEK / "dataset_ttd",
        FOLDER_PROYEK / "dataset_preprocessing_128"
    )
    for folder in folder_dataset:
        if folder.exists():
            try:
                path_gambar.relative_to(folder.resolve())
                return True
            except ValueError:
                continue
    return False


# ==========================================
# 4. PREPROCESSING GAMBAR BARU
# ==========================================

def preprocessing_gambar(lokasi_gambar):
    with Image.open(lokasi_gambar) as gambar:
        gambar = gambar.convert("L")
        gambar = gambar.resize(
            UKURAN_GAMBAR,
            Image.Resampling.LANCZOS
        )
        array_gambar = np.asarray(
            gambar,
            dtype=np.uint8
        )

    return array_gambar


# ==========================================
# 5. EKSTRAKSI FITUR HOG
# ==========================================

def ekstraksi_hog(gambar):
    fitur = hog(
        gambar,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        channel_axis=None
    )

    if len(fitur) != JUMLAH_FITUR:
        raise ValueError(
            f"HOG menghasilkan {len(fitur)} fitur, "
            f"bukan {JUMLAH_FITUR}."
        )

    return fitur.reshape(1, -1)


# ==========================================
# 6. MELATIH MODEL HOG + PCA + NBC
# ==========================================

def latih_model(X, y):
    model_pca_nbc = Pipeline([
        (
            "pca",
            PCA(
                n_components=VARIANSI_PCA,
                svd_solver="full"
            )
        ),
        ("nbc", GaussianNB())
    ])
    model_pca_nbc.fit(X, y)

    return model_pca_nbc


# ==========================================
# 7. PREDIKSI PEMILIK
# ==========================================

def prediksi_pemilik(model, fitur_baru):
    prediksi = model.predict(fitur_baru)[0]

    skor = model.predict_proba(fitur_baru)[0]
    urutan_kelas = model.classes_

    return prediksi, urutan_kelas, skor


# ==========================================
# 8. PROGRAM UTAMA
# ==========================================

def main():
    print("=" * 55)
    print("PENGUJIAN TANDA TANGAN BARU - HOG + PCA + NBC")
    print("=" * 55)

    print("\nMemuat dataset HOG...")
    X, y = muat_dataset()

    print(f"Jumlah gambar pelatihan: {len(X)}")
    print(f"Jumlah fitur HOG      : {X.shape[1]}")
    print(f"Jumlah kelas pemilik  : {y.nunique()}")

    print("\nMelatih model HOG + PCA + NBC...")
    model_pca_nbc = latih_model(X, y)
    jumlah_komponen = model_pca_nbc.named_steps["pca"].n_components_

    print(f"Model selesai dilatih (Komponen PCA 95%: {jumlah_komponen}).")

    print("\nPilih gambar tanda tangan yang akan diuji.")
    lokasi_gambar = pilih_gambar()

    if lokasi_gambar is None:
        print("Pengujian dibatalkan karena gambar belum dipilih.")
        return

    print(f"\nGambar yang dipilih: {lokasi_gambar.name}")

    gambar = preprocessing_gambar(lokasi_gambar)
    fitur_baru = ekstraksi_hog(gambar)

    pred_pca, kelas_pca, skor_pca = prediksi_pemilik(
        model_pca_nbc,
        fitur_baru
    )

    print("\n" + "=" * 55)
    print("HASIL PREDIKSI (HOG + PCA + NBC)")
    print("=" * 55)
    print(f"Prediksi pemilik: {pred_pca}")

    print("\nSkor model per kelas:")
    for nama_kelas, nilai in zip(kelas_pca, skor_pca):
        print(f"{nama_kelas}: {nilai * 100:.2f}%")

    print("\nCatatan:")
    print(
        "Skor di atas merupakan probabilitas keluaran model NBC, "
        "bukan jaminan kepastian identitas."
    )
    if termasuk_folder_dataset(lokasi_gambar):
        print(
            "Peringatan: gambar yang dipilih berada di dalam folder dataset pelatihan."
        )


if __name__ == "__main__":
    main()
