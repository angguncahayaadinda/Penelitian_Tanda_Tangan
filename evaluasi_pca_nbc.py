from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

# ==========================================
# 1. PENGATURAN FILE
# ==========================================

FOLDER_PROYEK = Path(__file__).resolve().parent

FILE_EXCEL = (
    FOLDER_PROYEK
    / "hasil_ekstraksi_128"
    / "hasil_ekstraksi_hog_128.xlsx"
)
SHEET_HOG = "Hasil Ekstraksi HOG"

# PCA mempertahankan 95% variasi data
VARIANSI_PCA = 0.95


def cari_kolom_pemilik(data):
    nama_yang_dikenali = {
        "pemilik",
        "nama_pemilik",
        "label",
        "kelas",
        "class",
        "owner"
    }

    for kolom in data.columns:
        nama = kolom.lower().replace(" ", "_")
        if nama in nama_yang_dikenali:
            return kolom

    return None


def ambil_fitur(data):
    kolom_fitur = [
        kolom for kolom in data.columns
        if str(kolom).lower().startswith("hog_")
    ]

    if not kolom_fitur:
        raise ValueError("Kolom fitur berawalan 'hog_' tidak ditemukan.")

    fitur = data[kolom_fitur].apply(pd.to_numeric, errors="coerce")

    if fitur.isna().any().any():
        raise ValueError(
            "Ada fitur kosong atau bukan angka. "
            "Periksa kembali Excel hasil HOG."
        )

    return fitur


def main():
    if not FILE_EXCEL.exists():
        raise FileNotFoundError(f"File Excel tidak ditemukan:\n{FILE_EXCEL}")

    df = pd.read_excel(FILE_EXCEL, sheet_name=SHEET_HOG)
    df.columns = df.columns.astype(str).str.strip()

    print("=" * 55)
    print("EVALUASI STRATIFIED 5-FOLD CV - HOG + PCA + NBC")
    print("=" * 55)

    label_kolom = cari_kolom_pemilik(df)
    if label_kolom is None:
        raise ValueError("Kolom label pemilik tidak ditemukan.")

    y = df[label_kolom].astype(str).str.strip()
    X = ambil_fitur(df).reset_index(drop=True)

    if len(X) != len(y):
        raise ValueError("Jumlah fitur dan label tidak sama.")
    if X.shape[1] != 8100:
        raise ValueError(f"Jumlah fitur terbaca {X.shape[1]}, bukan 8100.")

    print(f"\nJumlah gambar       : {len(X)}")
    print(f"Jumlah fitur HOG    : {X.shape[1]}")
    print(f"Jumlah kelas pemilik: {y.nunique()}")
    print("\nJumlah gambar per pemilik:")
    print(y.value_counts().sort_index())

    # ==========================================
    # 2. MODEL HOG + PCA + NBC
    # ==========================================

    model_pca_nbc = Pipeline([
        ("pca", PCA(n_components=VARIANSI_PCA, svd_solver="full")),
        ("nbc", GaussianNB())
    ])

    # ==========================================
    # 3. STRATIFIED 5-FOLD CROSS-VALIDATION
    # ==========================================

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    hasil = []

    for nomor_fold, (indeks_latih, indeks_uji) in enumerate(cv.split(X, y), start=1):
        X_latih = X.iloc[indeks_latih]
        X_uji = X.iloc[indeks_uji]
        y_latih = y.iloc[indeks_latih]
        y_uji = y.iloc[indeks_uji]

        pca_nbc = clone(model_pca_nbc)
        pca_nbc.fit(X_latih, y_latih)

        prediksi_pca = pca_nbc.predict(X_uji)
        akurasi_pca = accuracy_score(y_uji, prediksi_pca)
        jumlah_komponen = pca_nbc.named_steps["pca"].n_components_

        hasil.append({
            "Fold": nomor_fold,
            "Akurasi_HOG_PCA_NBC": akurasi_pca,
            "Jumlah_Komponen_PCA": jumlah_komponen
        })

    df_hasil = pd.DataFrame(hasil)

    print("\n" + "=" * 70)
    print("HASIL SETIAP FOLD (HOG + PCA + NBC)")
    print("=" * 70)
    for _, baris in df_hasil.iterrows():
        print(f"\nFold {int(baris['Fold'])}")
        print(f"HOG + PCA + NBC: {baris['Akurasi_HOG_PCA_NBC'] * 100:.2f}%")
        print(f"Komponen PCA   : {int(baris['Jumlah_Komponen_PCA'])}")

    rata_pca = df_hasil["Akurasi_HOG_PCA_NBC"].mean() * 100
    std_pca = df_hasil["Akurasi_HOG_PCA_NBC"].std(ddof=1) * 100
    rata_komponen = df_hasil["Jumlah_Komponen_PCA"].mean()

    print("\n" + "=" * 70)
    print("RINGKASAN EVALUASI 5-FOLD CV")
    print("=" * 70)
    print(f"HOG + PCA + NBC       : {rata_pca:.2f}% (SD {std_pca:.2f}%)")
    print(f"Fitur HOG awal        : {X.shape[1]}")
    print(f"Rata-rata komponen PCA: {rata_komponen:.1f}")

    folder_hasil = FOLDER_PROYEK / "hasil_evaluasi"
    folder_hasil.mkdir(parents=True, exist_ok=True)
    file_csv = folder_hasil / "hasil_cv_hog_pca_nbc.csv"
    df_hasil.to_csv(file_csv, index=False)

    print(f"\nHasil detail disimpan di:\n{file_csv}")
    print("\nEvaluasi 5-Fold CV selesai.")


if __name__ == "__main__":
    main()
