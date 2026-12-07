
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from skimage.feature import hog
from skimage import exposure
from openpyxl.utils import get_column_letter


# ==========================================
# 1. LOKASI FOLDER
# ==========================================

FOLDER_PROYEK = Path(__file__).resolve().parent

FOLDER_INPUT = FOLDER_PROYEK / "dataset_preprocessing_128"

FOLDER_OUTPUT = FOLDER_PROYEK / "hasil_ekstraksi_128"

FILE_EXCEL = FOLDER_OUTPUT / "hasil_ekstraksi_hog_128.xlsx"
FILE_DETAIL_HOG = FOLDER_OUTPUT / "perhitungan_hog_detail.xlsx"

# Folder untuk menyimpan gambar visualisasi HOG
FOLDER_VISUALISASI = FOLDER_OUTPUT / "visualisasi_hog"


# ==========================================
# 2. PARAMETER HOG
# ==========================================

UKURAN_GAMBAR = (128, 128)

ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)

# Jumlah fitur HOG untuk gambar 128 x 128
JUMLAH_FITUR = 8100
NAMA_SHEET = "Hasil Ekstraksi HOG"


# ==========================================
# 3. FUNGSI EKSTRAKSI HOG
# ==========================================

def atur_tampilan_sheet(sheet):
    """Atur tampilan dasar sheet tanpa membebani ukuran file Excel."""
    sheet.freeze_panes = "C2"
    sheet_view = sheet.views.sheetView[0]
    if sheet_view.selection:
        sheet_view.selection[-1].activeCell = "C2"
        sheet_view.selection[-1].sqref = "C2"
    sheet.column_dimensions["A"].width = 18
    sheet.column_dimensions["B"].width = 30


def simpan_excel_aman(path_target, tulis_fn):
    """Tulis file Excel lewat file sementara agar tidak korup jika gagal."""
    file_sementara = path_target.with_name(f"{path_target.stem}_tmp.xlsx")
    try:
        with pd.ExcelWriter(file_sementara, engine="openpyxl") as writer:
            tulis_fn(writer)
        file_sementara.replace(path_target)
    except PermissionError as error:
        if file_sementara.exists():
            file_sementara.unlink()
        raise PermissionError(
            f"Tidak dapat menyimpan {path_target}. "
            "Tutup file Excel tersebut terlebih dahulu jika sedang dibuka."
        ) from error
    except Exception:
        if file_sementara.exists():
            file_sementara.unlink()
        raise


def ekspor_detail_hog_sampel(nama_pemilik, nama_file, gambar_array, fitur_skimage):
    """Simpan rincian 9 tahap perhitungan HOG pada 1 gambar sampel ke Excel."""
    tinggi, lebar = gambar_array.shape
    cell_h, cell_w = PIXELS_PER_CELL
    block_h, block_w = CELLS_PER_BLOCK
    n_cell_r = tinggi // cell_h
    n_cell_c = lebar // cell_w
    n_block_r = n_cell_r - block_h + 1
    n_block_c = n_cell_c - block_w + 1
    fitur_per_block = block_h * block_w * ORIENTATIONS

    img_f = gambar_array.astype(np.float64)
    gx = np.zeros_like(img_f)
    gy = np.zeros_like(img_f)
    gx[:, 1:-1] = img_f[:, 2:] - img_f[:, :-2]
    gy[1:-1, :] = img_f[2:, :] - img_f[:-2, :]

    magnitude = np.hypot(gx, gy)
    orientation = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    # Histogram 9 orientation bins untuk setiap cell 8x8
    hist_cell = np.zeros((n_cell_r, n_cell_c, ORIENTATIONS), dtype=np.float64)
    baris_cell = []
    lebar_bin = 180.0 / ORIENTATIONS
    kolom_bin = [
        f"bin_{b + 1}_{int(b * lebar_bin)}_{int((b + 1) * lebar_bin)}_deg"
        for b in range(ORIENTATIONS)
    ]

    for r in range(n_cell_r):
        for c in range(n_cell_c):
            c_mag = magnitude[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            c_ori = orientation[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            for b in range(ORIENTATIONS):
                lo = b * lebar_bin
                hi = (b + 1) * lebar_bin
                mask = (c_ori >= lo) & (c_ori < hi)
                hist_cell[r, c, b] = c_mag[mask].sum() / (cell_h * cell_w)

            entri = {
                "cell_row": r,
                "cell_col": c,
                "piksel_y": f"{r * cell_h}-{(r + 1) * cell_h - 1}",
                "piksel_x": f"{c * cell_w}-{(c + 1) * cell_w - 1}"
            }
            for b, nama_bin in enumerate(kolom_bin):
                entri[nama_bin] = hist_cell[r, c, b]
            baris_cell.append(entri)

    # Pembentukan block 2x2 cell & normalisasi L2-Hys
    eps = 1e-5
    baris_block_awal = []
    baris_block_norm = []
    baris_vektor = []
    kolom_fitur_block = [f"f_{i + 1}" for i in range(fitur_per_block)]
    nomor_fitur = 1

    for br in range(n_block_r):
        for bc in range(n_block_c):
            blk = hist_cell[br:br + block_h, bc:bc + block_w, :]
            vec_awal = blk.ravel()
            l2_awal = float(np.sqrt(np.sum(vec_awal ** 2) + eps ** 2))
            vec_l2 = vec_awal / l2_awal
            vec_clip = np.minimum(vec_l2, 0.2)
            l2_akhir = float(np.sqrt(np.sum(vec_clip ** 2) + eps ** 2))
            vec_norm = vec_clip / l2_akhir

            info_block = {
                "block_row": br,
                "block_col": bc,
                "cell_anggota": (
                    f"({br},{bc}),({br},{bc + 1}),({br + 1},{bc}),({br + 1},{bc + 1})"
                )
            }

            entri_awal = dict(info_block)
            entri_awal["L2_norm_awal"] = l2_awal
            for k, val in enumerate(vec_awal):
                entri_awal[kolom_fitur_block[k]] = float(val)
            baris_block_awal.append(entri_awal)

            entri_norm = dict(info_block)
            entri_norm["L2_norm_awal"] = l2_awal
            entri_norm["L2_norm_setelah_clip_0_2"] = l2_akhir
            for k, val in enumerate(vec_norm):
                entri_norm[kolom_fitur_block[k]] = float(val)
            baris_block_norm.append(entri_norm)

            for cr in range(block_h):
                for cc in range(block_w):
                    for b in range(ORIENTATIONS):
                        idx_dalam_block = (cr * block_w + cc) * ORIENTATIONS + b
                        val_norm = float(vec_norm[idx_dalam_block])
                        val_sk = float(fitur_skimage[nomor_fitur - 1])
                        baris_vektor.append({
                            "nomor_fitur": nomor_fitur,
                            "nama_fitur": f"hog_{nomor_fitur}",
                            "block": f"({br},{bc})",
                            "cell": f"({br + cr},{bc + cc})",
                            "bin_orientasi": kolom_bin[b],
                            "nilai_sebelum_norm": float(vec_awal[idx_dalam_block]),
                            "nilai_L2_Hys": val_norm,
                            "nilai_skimage_hog": val_sk,
                            "selisih_absolut": abs(val_norm - val_sk)
                        })
                        nomor_fitur += 1

    selisih_maks = max(x["selisih_absolut"] for x in baris_vektor)

    df_ringkasan = pd.DataFrame([
        ("Sampel pemilik", nama_pemilik),
        ("Nama file sampel", nama_file),
        ("1. Ukuran gambar grayscale", f"{tinggi} x {lebar} piksel"),
        ("2. Rumus gradien Gx & Gy", "Gx = I(y,x+1) - I(y,x-1); Gy = I(y+1,x) - I(y-1,x); tepi = 0"),
        ("3. Rumus magnitude", "M = sqrt(Gx^2 + Gy^2)"),
        ("4. Rumus orientation", "theta = atan2(Gy, Gx) * 180 / pi mod 180 (rentang 0 - 180 derajat)"),
        ("5. Jumlah orientation bins", f"{ORIENTATIONS} bin (lebar {lebar_bin:.0f} derajat per bin)"),
        ("6. Ukuran & jumlah cell", f"{cell_h} x {cell_w} piksel -> ({tinggi}/{cell_h}) x ({lebar}/{cell_w}) = {n_cell_r} x {n_cell_c} = {n_cell_r * n_cell_c} cell"),
        ("7. Ukuran & jumlah block", f"{block_h} x {block_w} cell -> ({n_cell_r}-{block_h}+1) x ({n_cell_c}-{block_w}+1) = {n_block_r} x {n_block_c} = {n_block_r * n_block_c} block"),
        ("8. Normalisasi block", "L2-Hys (L2 norm, clip maksimum 0.2, lalu re-normalisasi L2)"),
        ("9. Perhitungan jumlah fitur HOG", f"{n_block_r * n_block_c} block x {block_h * block_w} cell/block x {ORIENTATIONS} bin = {n_block_r * n_block_c * fitur_per_block} fitur"),
        ("Selisih maks manual vs skimage", selisih_maks)
    ], columns=["Tahap / Parameter", "Nilai / Keterangan"])

    kolom_piksel = [f"x_{i}" for i in range(lebar)]
    indeks_piksel = [f"y_{i}" for i in range(tinggi)]

    def tulis_detail(writer):
        df_ringkasan.to_excel(writer, sheet_name="Ringkasan_HOG", index=False)
        pd.DataFrame(gambar_array, index=indeks_piksel, columns=kolom_piksel).to_excel(
            writer, sheet_name="1_Grayscale"
        )
        pd.DataFrame(gx, index=indeks_piksel, columns=kolom_piksel).to_excel(
            writer, sheet_name="2a_Gradient_Gx"
        )
        pd.DataFrame(gy, index=indeks_piksel, columns=kolom_piksel).to_excel(
            writer, sheet_name="2b_Gradient_Gy"
        )
        pd.DataFrame(magnitude, index=indeks_piksel, columns=kolom_piksel).to_excel(
            writer, sheet_name="3_Magnitude"
        )
        pd.DataFrame(orientation, index=indeks_piksel, columns=kolom_piksel).to_excel(
            writer, sheet_name="4_Orientation"
        )
        pd.DataFrame(baris_cell).to_excel(
            writer, sheet_name="5_6_Cell_Histogram_9Bin", index=False
        )
        pd.DataFrame(baris_block_awal).to_excel(
            writer, sheet_name="7_Block_2x2", index=False
        )
        pd.DataFrame(baris_block_norm).to_excel(
            writer, sheet_name="8_Normalisasi_L2_Hys", index=False
        )
        pd.DataFrame(baris_vektor).to_excel(
            writer, sheet_name="9_Vektor_Fitur_8100", index=False
        )

        # Sheet contoh asal angka dengan rumus Excel langsung ke sheet matriks
        ys, xs = np.where((np.abs(gx) > 10) & (np.abs(gy) > 10))
        y0, x0 = (int(ys[0]), int(xs[0])) if len(ys) > 0 else (1, 1)
        c_kanan = f"'1_Grayscale'!{get_column_letter(x0 + 3)}{y0 + 2}"
        c_kiri = f"'1_Grayscale'!{get_column_letter(x0 + 1)}{y0 + 2}"
        c_bawah = f"'1_Grayscale'!{get_column_letter(x0 + 2)}{y0 + 3}"
        c_atas = f"'1_Grayscale'!{get_column_letter(x0 + 2)}{y0 + 1}"

        contoh_rows = [
            ("Tahap", "Keterangan", "Hasil Rumus Excel", "Rumus yang Dipakai"),
            (f"1. Grayscale (y={y0}, x={x0})", "Intensitas kanan I(y,x+1)", f"={c_kanan}", c_kanan),
            (f"1. Grayscale (y={y0}, x={x0})", "Intensitas kiri I(y,x-1)", f"={c_kiri}", c_kiri),
            ("2a. Gradien Gx", "Gx = I(y,x+1) - I(y,x-1)", "=C2-C3", "C2 - C3"),
            (f"1. Grayscale (y={y0}, x={x0})", "Intensitas bawah I(y+1,x)", f"={c_bawah}", c_bawah),
            (f"1. Grayscale (y={y0}, x={x0})", "Intensitas atas I(y-1,x)", f"={c_atas}", c_atas),
            ("2b. Gradien Gy", "Gy = I(y+1,x) - I(y-1,x)", "=C5-C6", "C5 - C6"),
            ("3. Magnitude", "M = sqrt(Gx^2 + Gy^2)", "=SQRT(C4^2+C7^2)", "SQRT(C4^2 + C7^2)"),
            ("4. Orientation (derajat)", "atan2(Gy, Gx) mod 180 (Excel: ATAN2(Gx, Gy))", "=MOD(DEGREES(ATAN2(C4,C7)),180)", "MOD(DEGREES(ATAN2(C4, C7)), 180)"),
            ("5-6. Cell (0,0) Bin 1", "Rata-rata magnitudo di bin 0-20 deg (64 piksel)", "='5_6_Cell_Histogram_9Bin'!E2", "'5_6_Cell_Histogram_9Bin'!E2"),
            ("7. Block (0,0) Norm Awal", "L2_norm_awal = sqrt(sum(v^2) + eps^2)", "=SQRT(SUMSQ('7_Block_2x2'!E2:AN2)+0.00001^2)", "SQRT(SUMSQ('7_Block_2x2'!E2:AN2) + 1e-10)"),
            ("8a. L2 Tahap 1 (hog_1)", "v_1 / L2_norm_awal", "='7_Block_2x2'!E2/C11", "'7_Block_2x2'!E2 / C11"),
            ("8b. Clipping 0,2 (hog_1)", "min(v_L2, 0.2)", "=MIN(C12,0.2)", "MIN(C12, 0.2)"),
            ("8c. Norm Akhir Block (0,0)", "L2_norm_setelah_clip_0_2", "='8_Normalisasi_L2_Hys'!E2", "'8_Normalisasi_L2_Hys'!E2"),
            ("8d. Nilai Final hog_1", "v_clip / L2_norm_akhir", "=C13/C14", "C13 / C14"),
            ("9. Total Fitur HOG", "225 block x 4 cell x 9 bin", "=(COUNTA('7_Block_2x2'!A2:A226))*4*9", "COUNTA(block) * 4 * 9")
        ]
        pd.DataFrame(contoh_rows[1:], columns=contoh_rows[0]).to_excel(
            writer, sheet_name="Contoh_Asal_Angka", index=False
        )
        ws_contoh = writer.sheets["Contoh_Asal_Angka"]
        ws_contoh.column_dimensions["A"].width = 28
        ws_contoh.column_dimensions["B"].width = 44
        ws_contoh.column_dimensions["C"].width = 22
        ws_contoh.column_dimensions["D"].width = 48

    simpan_excel_aman(FILE_DETAIL_HOG, tulis_detail)


def ekstraksi_fitur_hog():

    # Membuat folder output
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

    # Membuat folder visualisasi
    FOLDER_VISUALISASI.mkdir(parents=True, exist_ok=True)

    if not FOLDER_INPUT.exists():
        print("Folder input tidak ditemukan:", FOLDER_INPUT)
        print("Pastikan preprocessing sudah dijalankan.")
        return

    daftar_identitas = []
    daftar_fitur = []
    sampel_detail = None

    jumlah_gagal = 0
    jumlah_visualisasi = 0

    # ==========================================
    # 4. MEMBACA DATASET
    # ==========================================

    for folder_pemilik in sorted(FOLDER_INPUT.iterdir()):

        if not folder_pemilik.is_dir():
            continue

        nama_pemilik = folder_pemilik.name

        for file_gambar in sorted(folder_pemilik.iterdir()):

            if file_gambar.suffix.lower() not in (
                ".jpg", ".jpeg", ".png",
                ".bmp", ".tif", ".tiff"
            ):
                continue

            try:

                # ==================================
                # 5. MEMBACA GAMBAR PREPROCESSING
                # ==================================

                with Image.open(file_gambar) as img:

                    if img.mode != "L":
                        raise ValueError(
                            "Gambar belum grayscale."
                        )

                    if img.size != UKURAN_GAMBAR:
                        raise ValueError(
                            f"Ukuran gambar salah: {img.size}"
                        )

                    gambar_array = np.asarray(
                        img,
                        dtype=np.uint8
                    )

                # ==================================
                # 6. EKSTRAKSI FITUR HOG
                # ==================================

                fitur, gambar_hog = hog(
                    gambar_array,
                    orientations=ORIENTATIONS,
                    pixels_per_cell=PIXELS_PER_CELL,
                    cells_per_block=CELLS_PER_BLOCK,
                    block_norm="L2-Hys",
                    visualize=True,
                    channel_axis=None
                )

                # Memeriksa jumlah fitur
                if len(fitur) != JUMLAH_FITUR:
                    raise ValueError(
                        f"Jumlah fitur tidak sesuai: {len(fitur)}"
                    )

                # Memeriksa nilai fitur
                if not np.all(np.isfinite(fitur)):
                    raise ValueError(
                        "Fitur mengandung NaN atau infinity."
                    )

                # ==================================
                # 7. MENYIMPAN VISUALISASI HOG
                # ==================================

                # Mengatur intensitas gambar visualisasi
                if gambar_hog.max() > gambar_hog.min():

                    gambar_hog_normalisasi = (
                        exposure.rescale_intensity(
                            gambar_hog,
                            in_range="image",
                            out_range=(0, 255)
                        )
                    )

                else:
                    gambar_hog_normalisasi = np.zeros_like(
                        gambar_hog
                    )

                gambar_hog_normalisasi = (
                    gambar_hog_normalisasi.astype(np.uint8)
                )

                # Membuat folder berdasarkan pemilik
                folder_pemilik_output = (
                    FOLDER_VISUALISASI / nama_pemilik
                )

                folder_pemilik_output.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # Nama file visualisasi
                file_output_hog = (
                    folder_pemilik_output
                    / f"{file_gambar.stem}_hog.png"
                )

                # Menyimpan gambar HOG
                Image.fromarray(
                    gambar_hog_normalisasi
                ).save(file_output_hog)

                jumlah_visualisasi += 1

                # ==================================
                # 8. MENYIMPAN NILAI FITUR HOG
                # ==================================

                daftar_identitas.append({
                    "pemilik": nama_pemilik,
                    "nama_gambar": file_gambar.name
                })
                daftar_fitur.append(np.asarray(fitur, dtype=np.float64))

                if sampel_detail is None:
                    sampel_detail = (
                        nama_pemilik,
                        file_gambar.name,
                        gambar_array.copy(),
                        np.asarray(fitur, dtype=np.float64)
                    )

                print(
                    f"Berhasil: {nama_pemilik}/"
                    f"{file_gambar.name}"
                )

            except Exception as error:

                jumlah_gagal += 1

                print(
                    f"Gagal: {nama_pemilik}/"
                    f"{file_gambar.name}"
                    f" | Penyebab: {error}"
                )

    # ==========================================
    # 9. MEMBUAT DATAFRAME
    # ==========================================

    if not daftar_fitur:
        print("Tidak ada gambar yang berhasil diproses.")
        return

    df_identitas = pd.DataFrame(daftar_identitas)
    matriks_fitur = np.vstack(daftar_fitur)

    kolom_fitur = [
        f"hog_{i}"
        for i in range(1, JUMLAH_FITUR + 1)
    ]

    if len(df_identitas.columns) + len(kolom_fitur) > 16384:
        raise ValueError(
            "Jumlah kolom melebihi batas maksimal Excel (16.384)."
        )

    df_hasil = pd.concat(
        [
            df_identitas,
            pd.DataFrame(matriks_fitur, columns=kolom_fitur)
        ],
        axis=1
    )

    # ==========================================
    # 10. MENYIMPAN KE EXCEL (1 SHEET) & DETAIL HOG
    # ==========================================

    # Disimpan dalam 1 sheet tanpa auto_filter/format per sel agar tetap ringan di Excel.
    def tulis_utama(writer):
        df_hasil.to_excel(
            writer,
            sheet_name=NAMA_SHEET,
            index=False
        )
        atur_tampilan_sheet(writer.sheets[NAMA_SHEET])

    simpan_excel_aman(FILE_EXCEL, tulis_utama)
    if sampel_detail is not None:
        ekspor_detail_hog_sampel(*sampel_detail)

    # ==========================================
    # 11. LAPORAN HASIL
    # ==========================================

    print("\n======================================")
    print("       HASIL EKSTRAKSI HOG")
    print("======================================")

    print(f"Gambar berhasil       : {len(df_identitas)}")
    print(f"Gambar gagal          : {jumlah_gagal}")
    print(f"Visualisasi tersimpan : {jumlah_visualisasi}")

    print(f"Total fitur HOG       : {JUMLAH_FITUR}")
    print("Jumlah sheet          : 1")
    print(f"Nama sheet            : {NAMA_SHEET}")
    print(f"Jumlah kolom          : {df_hasil.shape[1]}")

    print(f"\nFile Excel:")
    print(FILE_EXCEL.resolve())

    print(f"\nFile Detail Langkah HOG (sampel):")
    print(FILE_DETAIL_HOG.resolve())

    print(f"\nFolder visualisasi HOG:")
    print(FOLDER_VISUALISASI.resolve())

    print("\nEkstraksi HOG selesai!")


# ==========================================
# 12. MENJALANKAN PROGRAM
# ==========================================

if __name__ == "__main__":
    ekstraksi_fitur_hog()
