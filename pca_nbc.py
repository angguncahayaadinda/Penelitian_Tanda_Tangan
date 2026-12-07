from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.naive_bayes import GaussianNB

BASE_DIR = Path(__file__).resolve().parent
FILE_HOG = BASE_DIR / "hasil_ekstraksi_128" / "hasil_ekstraksi_hog_128.xlsx"
SHEET_HOG = "Hasil Ekstraksi HOG"
FILE_MANIFEST = BASE_DIR / "hasil_pembagian_data" / "indeks_train_test.csv"
FOLDER_OUTPUT = BASE_DIR / "hasil_perhitungan_pca_nbc"
FILE_EXCEL = FOLDER_OUTPUT / "hasil_perhitungan_pca_nbc.xlsx"
VARIANSI_DIPERTAHANKAN = 0.95


def baca_hog():
    if not FILE_HOG.exists():
        raise FileNotFoundError(f"File HOG tidak ditemukan: {FILE_HOG}")
    df = pd.read_excel(FILE_HOG, sheet_name=SHEET_HOG)
    df.columns = df.columns.astype(str).str.strip()
    for kolom in ("pemilik", "nama_gambar"):
        if kolom not in df.columns:
            raise ValueError(f"Kolom {kolom} tidak ditemukan di sheet HOG.")

    cols = [c for c in df.columns if str(c).startswith("hog_")]
    z = df[cols].apply(pd.to_numeric, errors="coerce")
    if z.isna().any().any():
        raise ValueError("Ada nilai fitur HOG kosong atau tidak numerik.")

    X = z.to_numpy(dtype=np.float64)
    y = df["pemilik"].astype(str).str.strip().to_numpy()
    nama = df["nama_gambar"].astype(str).to_numpy()
    if X.shape[1] != 8100:
        raise ValueError(f"Ditemukan {X.shape[1]} fitur, seharusnya 8100.")
    return X, y, nama


def simpan_matriks_di_sheet(
    writer,
    nama_sheet,
    matriks,
    indeks_baris=None,
    prefix="nilai",
    start_kolom=1,
    kolom_tambahan=None
):
    """Simpan matriks numerik dengan nama kolom yang eksplisit."""
    if indeks_baris is None:
        indeks_baris = np.arange(matriks.shape[0])
    df = pd.DataFrame(
        matriks,
        columns=[f"{prefix}_{start_kolom + i}" for i in range(matriks.shape[1])]
    )
    if kolom_tambahan is not None:
        for pos, (nama_kolom, nilai_kolom) in enumerate(kolom_tambahan.items()):
            df.insert(pos, nama_kolom, nilai_kolom)
    df.insert(0, "indeks", indeks_baris)
    df.to_excel(writer, sheet_name=nama_sheet[:31], index=False)


def main():
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    if not FILE_MANIFEST.exists():
        raise FileNotFoundError("Jalankan pembagian_data.py terlebih dahulu.")

    X, y, nama = baca_hog()
    manifest = pd.read_csv(FILE_MANIFEST)
    if len(manifest) != len(y):
        raise ValueError("Jumlah baris manifest tidak sama dengan dataset HOG.")
    if not np.array_equal(manifest["pemilik"].astype(str).to_numpy(), y):
        raise ValueError("Label manifest tidak sesuai urutan dataset HOG.")
    if not np.array_equal(manifest["nama_gambar"].astype(str).to_numpy(), nama):
        raise ValueError("Nama gambar manifest tidak sesuai urutan dataset HOG.")

    idx_train = manifest.index[manifest["bagian"] == "data_latih"].to_numpy()
    idx_test = manifest.index[manifest["bagian"] == "data_uji"].to_numpy()
    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    # PCA dihitung melalui kovarians dual agar efisien untuk 8100 fitur dan 140 data latih.
    # PCA hanya menggunakan data latih; data uji hanya diproyeksikan dengan komponen yang sama.
    mean_fitur = X_train.mean(axis=0)
    X_centered = X_train - mean_fitur
    kovarians_dual = (X_centered @ X_centered.T) / (len(X_centered) - 1)
    nilai_eigen_semua, vektor_eigen_semua = np.linalg.eigh(kovarians_dual)
    urutan = np.argsort(nilai_eigen_semua)[::-1]
    nilai_eigen_semua = np.maximum(nilai_eigen_semua[urutan], 0)
    vektor_eigen_semua = vektor_eigen_semua[:, urutan]
    total_variansi = nilai_eigen_semua.sum()
    if total_variansi <= 0:
        raise ValueError("Total variansi data latih tidak valid untuk PCA.")
    rasio_semua = nilai_eigen_semua / total_variansi
    kumulatif_semua = np.cumsum(rasio_semua)
    jumlah_komponen = int(np.searchsorted(kumulatif_semua, VARIANSI_DIPERTAHANKAN) + 1)
    nilai_eigen = nilai_eigen_semua[:jumlah_komponen]
    vektor_eigen = vektor_eigen_semua[:, :jumlah_komponen]

    # Mengubah eigenvector dual menjadi eigenvector pada ruang fitur (8100 dimensi).
    komponen_pca = (vektor_eigen.T @ X_centered) / np.sqrt(
        (len(X_train) - 1) * nilai_eigen
    )[:, None]
    X_train_pca = X_centered @ komponen_pca.T
    X_test_pca = (X_test - mean_fitur) @ komponen_pca.T
    rasio_variansi_pca = rasio_semua[:jumlah_komponen]
    variansi_kumulatif_pca = np.cumsum(rasio_variansi_pca)

    # Latih Gaussian Naive Bayes pada hasil PCA.
    nbc = GaussianNB()
    nbc.fit(X_train_pca, y_train)
    prediksi_pca = nbc.predict(X_test_pca)
    probabilitas_pca = nbc.predict_proba(X_test_pca)

    # Ringkasan PCA.
    df_ringkasan = pd.DataFrame({
        "Keterangan": [
            "Jumlah data latih", "Jumlah data uji", "Jumlah fitur HOG awal",
            "Variansi yang ditargetkan", "Jumlah komponen PCA",
            "Total explained variance ratio", "Jumlah kelas"
        ],
        "Nilai": [len(X_train), len(X_test), X.shape[1], VARIANSI_DIPERTAHANKAN,
                  jumlah_komponen, rasio_variansi_pca.sum(), len(nbc.classes_)]
    })
    df_mean = pd.DataFrame({"fitur": [f"hog_{i+1}" for i in range(X.shape[1])], "mean_latih": mean_fitur})
    df_eigen = pd.DataFrame({
        "komponen": np.arange(1, len(nilai_eigen_semua) + 1),
        "eigenvalue_kovarians_dual": nilai_eigen_semua,
        "rasio_variansi": rasio_semua,
        "variansi_kumulatif": kumulatif_semua,
        "dipilih_pca_95": [
            "Ya" if i < jumlah_komponen else "Tidak"
            for i in range(len(nilai_eigen_semua))
        ]
    })
    df_variansi = pd.DataFrame({
        "komponen": np.arange(1, jumlah_komponen + 1),
        "eigenvalue": nilai_eigen,
        "rasio_variansi": rasio_variansi_pca,
        "persen_variansi": rasio_variansi_pca * 100,
        "variansi_kumulatif": variansi_kumulatif_pca,
        "persen_kumulatif": variansi_kumulatif_pca * 100
    })

    # Parameter Gaussian NBC: jumlah data latih, prior, mean, varians (setelah smoothing).
    kelas = nbc.classes_
    jumlah_per_kelas = [int((y_train == label).sum()) for label in kelas]
    df_prior = pd.DataFrame({
        "kelas": kelas,
        "jumlah_data_latih": jumlah_per_kelas,
        "prior": nbc.class_prior_
    })
    df_mean_nbc = pd.DataFrame(nbc.theta_, columns=[f"PC{i+1}" for i in range(jumlah_komponen)])
    df_mean_nbc.insert(0, "kelas", kelas)
    df_var_nbc = pd.DataFrame(nbc.var_, columns=[f"PC{i+1}" for i in range(jumlah_komponen)])
    df_var_nbc.insert(0, "kelas", kelas)

    # Likelihood Gaussian & posterior probability per kelas untuk setiap data uji.
    log_likelihood = []
    log_joint = []
    for i, x in enumerate(X_test_pca):
        for k, label in enumerate(kelas):
            var = nbc.var_[k]
            mu = nbc.theta_[k]
            kontribusi = -0.5 * (np.log(2 * np.pi * var) + ((x - mu) ** 2) / var)
            jumlah_log_likelihood = kontribusi.sum()
            prior = nbc.class_prior_[k]
            post = float(probabilitas_pca[i, k])
            log_likelihood.append({
                "indeks_dataset": int(idx_test[i]),
                "nama_gambar": nama[idx_test[i]],
                "pemilik_asli": y_test[i],
                "kelas": label,
                "log_likelihood": jumlah_log_likelihood
            })
            log_joint.append({
                "indeks_dataset": int(idx_test[i]),
                "nama_gambar": nama[idx_test[i]],
                "pemilik_asli": y_test[i],
                "kelas": label,
                "log_prior": np.log(prior),
                "log_likelihood": jumlah_log_likelihood,
                "log_posterior_tidak_ternormalisasi": np.log(prior) + jumlah_log_likelihood,
                "exp_relatif": 0.0,
                "posterior_probability": post,
                "posterior_persen": post * 100,
                "prediksi_HOG_PCA_NBC": prediksi_pca[i]
            })

    df_perbandingan_prob = pd.DataFrame({
        "indeks_dataset": idx_test,
        "nama_gambar": nama[idx_test],
        "pemilik_asli": y_test,
    })
    for i, label in enumerate(nbc.classes_):
        df_perbandingan_prob[f"prob_PCA_{label}"] = probabilitas_pca[:, i]
    df_perbandingan_prob["probabilitas_tertinggi"] = probabilitas_pca.max(axis=1)
    df_perbandingan_prob["prediksi_HOG_PCA_NBC"] = prediksi_pca
    df_perbandingan_prob["status_prediksi"] = np.where(
        prediksi_pca == y_test, "Benar", "Salah"
    )

    info_latih = {"pemilik": y_train, "nama_gambar": nama[idx_train]}
    info_uji = {"pemilik": y_test, "nama_gambar": nama[idx_test]}
    X_test_centered = X_test - mean_fitur

    n_latih = len(X_train)
    n_uji = len(X_test)
    n_fitur = X.shape[1]
    kolom_akhir_hog = get_column_letter(3 + n_fitur)
    kolom_akhir_eigen = get_column_letter(1 + n_fitur)
    kolom_akhir_pca = get_column_letter(3 + jumlah_komponen)

    # Tabel rumus langkah reduksi 8.100 fitur HOG -> 117 komponen PCA
    df_penjelasan_rumus = pd.DataFrame([
        (
            "1. Data Fitur HOG Awal (X)",
            f"Matriks {n_latih} x {n_fitur} (latih) dan {n_uji} x {n_fitur} (uji)",
            "Sheet 'Data HOG Latih' dan 'Data HOG Uji'",
            "Setiap gambar memiliki 8.100 fitur HOG (hog_1 s/d hog_8100)."
        ),
        (
            "2. Mean Fitur Latih (mu_j)",
            f"mu_j = (1/{n_latih}) * SUM(X_i,j)",
            f"Rumus: =AVERAGE('Data HOG Latih'!D$2:D${n_latih + 1})",
            "Menghitung rata-rata tiap fitur dari 140 data latih (sheet 'Mean HOG Latih')."
        ),
        (
            "3. Pemusatan Data / Centering (X_c)",
            "X_c[i,j] = X[i,j] - mu_j",
            "Rumus: ='Data HOG Latih'!D2 - 'Mean HOG Latih'!$B$2",
            "Menggeser data agar berpusat di 0 sebelum kovarians (sheet 'Centering' & 'Centering Uji')."
        ),
        (
            "4. Matriks Kovarians Dual (C_dual)",
            f"C_dual = (X_c * X_c^T) / ({n_latih} - 1)",
            f"Ukuran {n_latih} x {n_latih} (sheet 'Kovarians Dual')",
            "Ekuivalen untuk mencari eigenvalue/eigenvector dari kovarians 8.100 x 8.100."
        ),
        (
            "5. Eigenvalue & Rasio Variansi",
            "C_dual * v_k = lambda_k * v_k ; Rasio_k = lambda_k / SUM(lambda)",
            f"Rumus: =B2/SUM($B$2:$B${n_latih + 1}) dan =SUM($C$2:C2)",
            "Mengurutkan nilai eigen terbesar ke terkecil dan menghitung kontribusi variansi (sheet 'Eigenvalue')."
        ),
        (
            "6. Pemilihan 117 Komponen (Target 95%)",
            "Cari K terkecil dengan SUM(Rasio_1..K) >= 0.95",
            f"Terpilih K = {jumlah_komponen} komponen ({rasio_variansi_pca.sum() * 100:.4f}%)",
            "Dari 140 komponen potensial, 117 komponen pertama sudah mewakili >= 95% informasi data."
        ),
        (
            "7. Eigenvector Ruang Fitur 8.100 (W)",
            f"W_k = (v_k^T * X_c) / SQRT(({n_latih} - 1) * lambda_k)",
            f"Ukuran {jumlah_komponen} x {n_fitur} (sheet 'Eigenvector PCA')",
            "Setiap baris W_k berisi 8.100 bobot proyeksi untuk membentuk komponen utama ke-k."
        ),
        (
            "8. Proyeksi 8.100 -> 117 Komponen (PC)",
            "PC[i,k] = SUM_{j=1..8100} (X_c[i,j] * W[k,j])",
            f"Rumus: =SUMPRODUCT(Centering!$D2:${kolom_akhir_hog}2, 'Eigenvector PCA'!$B2:${kolom_akhir_eigen}2)",
            "Perkalian titik antara 8.100 fitur centered dengan 8.100 bobot W_k menghasilkan 1 nilai PC_k."
        ),
    ], columns=["Tahap Reduksi", "Rumus Matematis", "Rumus Excel", "Penjelasan"])

    with pd.ExcelWriter(FILE_EXCEL, engine="openpyxl") as writer:
        df_ringkasan.to_excel(writer, sheet_name="Ringkasan", index=False)

        # Sheet khusus rumus reduksi 8.100 -> 117 + verifikasi rumus live pada sampel 1
        df_penjelasan_rumus.to_excel(writer, sheet_name="Rumus Reduksi PCA", index=False)
        ws_rumus = writer.sheets["Rumus Reduksi PCA"]
        ws_rumus.column_dimensions["A"].width = 34
        ws_rumus.column_dimensions["B"].width = 46
        ws_rumus.column_dimensions["C"].width = 58
        ws_rumus.column_dimensions["D"].width = 65

        start_demo = len(df_penjelasan_rumus) + 3
        ws_rumus.cell(
            row=start_demo,
            column=1,
            value="VERIFIKASI RUMUS EXCEL (SAMPEL DATA LATIH KE-1: 8.100 FITUR -> 117 KOMPONEN PCA)"
        )
        headers_demo = [
            "Komponen PCA",
            "Eigenvalue",
            "Rasio Variansi (%)",
            "Variansi Kumulatif (%)",
            "Rumus Excel (8.100 -> 1 PC)",
            "Hasil Rumus Excel (Sampel 1)",
            "Hasil Sheet Data PCA Latih",
            "Selisih"
        ]
        header_row = start_demo + 1
        for col_idx, judul in enumerate(headers_demo, start=1):
            ws_rumus.cell(row=header_row, column=col_idx, value=judul)

        for k in range(1, jumlah_komponen + 1):
            r_demo = header_row + k
            r_var = k + 1
            col_pc_latih = get_column_letter(3 + k)
            rumus_pc = f"=SUMPRODUCT(Centering!$D$2:${kolom_akhir_hog}$2,'Eigenvector PCA'!$B{r_var}:${kolom_akhir_eigen}{r_var})"
            ws_rumus.cell(row=r_demo, column=1, value=f"PC_{k}")
            ws_rumus.cell(row=r_demo, column=2, value=f"='Variansi PCA'!B{r_var}")
            ws_rumus.cell(row=r_demo, column=3, value=f"='Variansi PCA'!D{r_var}")
            ws_rumus.cell(row=r_demo, column=4, value=f"='Variansi PCA'!F{r_var}")
            ws_rumus.cell(row=r_demo, column=5, value=rumus_pc[1:])
            ws_rumus.cell(row=r_demo, column=6, value=rumus_pc)
            ws_rumus.cell(row=r_demo, column=7, value=float(X_train_pca[0, k - 1]))
            ws_rumus.cell(row=r_demo, column=8, value=f"=ABS(F{r_demo}-G{r_demo})")

        simpan_matriks_di_sheet(
            writer, "Data HOG Latih", X_train, idx_train, "hog", 1, info_latih
        )
        simpan_matriks_di_sheet(
            writer, "Data HOG Uji", X_test, idx_test, "hog", 1, info_uji
        )
        df_mean.to_excel(writer, sheet_name="Mean HOG Latih", index=False)
        ws_mean = writer.sheets["Mean HOG Latih"]
        for j in range(1, n_fitur + 1):
            col_hog = get_column_letter(3 + j)
            ws_mean.cell(
                row=j + 1,
                column=2,
                value=f"=AVERAGE('Data HOG Latih'!{col_hog}$2:{col_hog}${n_latih + 1})"
            )

        simpan_matriks_di_sheet(
            writer, "Centering", X_centered, idx_train, "hog", 1, info_latih
        )
        simpan_matriks_di_sheet(
            writer, "Centering Uji", X_test_centered, idx_test, "hog", 1, info_uji
        )
        simpan_matriks_di_sheet(writer, "Kovarians Dual", kovarians_dual, idx_train, "S")
        simpan_matriks_di_sheet(writer, "Vektor Eigen Dual", vektor_eigen, idx_train, "PC")

        df_eigen.to_excel(writer, sheet_name="Eigenvalue", index=False)
        ws_eigen = writer.sheets["Eigenvalue"]
        for r in range(2, len(nilai_eigen_semua) + 2):
            ws_eigen.cell(row=r, column=3, value=f"=B{r}/SUM($B$2:$B${len(nilai_eigen_semua) + 1})")
            ws_eigen.cell(row=r, column=4, value=f"=SUM($C$2:C{r})")
            if r == 2:
                ws_eigen.cell(row=r, column=5, value='="Ya"')
            else:
                ws_eigen.cell(row=r, column=5, value=f'=IF(E{r-1}="Ya",IF(D{r-1}<{VARIANSI_DIPERTAHANKAN},"Ya","Tidak"),"Tidak")')

        df_variansi.to_excel(writer, sheet_name="Variansi PCA", index=False)
        ws_var = writer.sheets["Variansi PCA"]
        for r in range(2, jumlah_komponen + 2):
            ws_var.cell(row=r, column=2, value=f"=Eigenvalue!B{r}")
            ws_var.cell(row=r, column=3, value=f"=Eigenvalue!C{r}")
            ws_var.cell(row=r, column=4, value=f"=C{r}*100")
            ws_var.cell(row=r, column=5, value=f"=SUM($C$2:C{r})")
            ws_var.cell(row=r, column=6, value=f"=E{r}*100")

        # Komponen PCA berukuran komponen x fitur (117 x 8100).
        simpan_matriks_di_sheet(writer, "Eigenvector PCA", komponen_pca, np.arange(1, jumlah_komponen+1), "hog")

        simpan_matriks_di_sheet(writer, "Data PCA Latih", X_train_pca, idx_train, "PC", 1, info_latih)
        ws_pca_latih = writer.sheets["Data PCA Latih"]
        for r in range(2, n_latih + 2):
            for k in range(1, jumlah_komponen + 1):
                ws_pca_latih.cell(
                    row=r,
                    column=3 + k,
                    value=f"=SUMPRODUCT(Centering!$D{r}:${kolom_akhir_hog}{r},'Eigenvector PCA'!$B{k + 1}:${kolom_akhir_eigen}{k + 1})"
                )

        simpan_matriks_di_sheet(writer, "Data PCA Uji", X_test_pca, idx_test, "PC", 1, info_uji)
        ws_pca_uji = writer.sheets["Data PCA Uji"]
        for r in range(2, n_uji + 2):
            for k in range(1, jumlah_komponen + 1):
                ws_pca_uji.cell(
                    row=r,
                    column=3 + k,
                    value=f"=SUMPRODUCT('Centering Uji'!$D{r}:${kolom_akhir_hog}{r},'Eigenvector PCA'!$B{k + 1}:${kolom_akhir_eigen}{k + 1})"
                )

        df_prior.to_excel(writer, sheet_name="Prior NBC", index=False)
        ws_prior = writer.sheets["Prior NBC"]
        for r in range(2, len(kelas) + 2):
            ws_prior.cell(row=r, column=3, value=f"=B{r}/SUM($B$2:$B${len(kelas) + 1})")

        df_mean_nbc.to_excel(writer, sheet_name="Mean NBC", index=False)
        df_var_nbc.to_excel(writer, sheet_name="Varians NBC", index=False)
        pd.DataFrame(log_likelihood).to_excel(writer, sheet_name="Likelihood Uji", index=False)
        pd.DataFrame(log_joint).to_excel(writer, sheet_name="Probabilitas NBC", index=False)
        ws_prob = writer.sheets["Probabilitas NBC"]
        n_kelas = len(kelas)
        for i_uji in range(n_uji):
            start_g = 2 + i_uji * n_kelas
            end_g = start_g + n_kelas - 1
            for k_idx in range(n_kelas):
                r = start_g + k_idx
                ws_prob.cell(row=r, column=5, value=f"=LN(INDEX('Prior NBC'!$C$2:$C${n_kelas + 1},MATCH(D{r},'Prior NBC'!$A$2:$A${n_kelas + 1},0)))")
                ws_prob.cell(row=r, column=7, value=f"=E{r}+F{r}")
                ws_prob.cell(row=r, column=8, value=f"=EXP(G{r}-MAX($G${start_g}:$G${end_g}))")
                ws_prob.cell(row=r, column=9, value=f"=H{r}/SUM($H${start_g}:$H${end_g})")
                ws_prob.cell(row=r, column=10, value=f"=I{r}*100")

        df_perbandingan_prob.to_excel(writer, sheet_name="Perbandingan Probabilitas", index=False)

        # Ringkasan terakhir menunjuk sel formula langsung
        ws_ringkasan = writer.sheets["Ringkasan"]
        ws_ringkasan.cell(row=6, column=2, value=f'=COUNTIF(Eigenvalue!E2:E{len(nilai_eigen_semua) + 1},"Ya")')
        ws_ringkasan.cell(row=7, column=2, value=f"='Variansi PCA'!E{jumlah_komponen + 1}")

    print("PROSES PCA DAN GAUSSIAN NAIVE BAYES SELESAI")
    print(f"Data latih: {len(X_train)} | Data uji: {len(X_test)}")
    print(f"Fitur awal: {X.shape[1]} | Komponen PCA: {jumlah_komponen}")
    print(f"Variansi dipertahankan: {rasio_variansi_pca.sum()*100:.4f}%")
    print(f"Akurasi HOG + PCA + NBC: {(prediksi_pca == y_test).mean()*100:.2f}%")
    print(f"Excel perhitungan: {FILE_EXCEL}")


if __name__ == "__main__":
    main()
