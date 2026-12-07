
from pathlib import Path
from PIL import Image

FOLDER_PROYEK = Path(__file__).resolve().parent
folder_input = FOLDER_PROYEK / "dataset_ttd"
folder_output = FOLDER_PROYEK / "dataset_preprocessing_128"

ukuran_target = 128

format_gambar = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

if not folder_input.exists():
    print("Folder dataset tidak ditemukan:", folder_input)

else:
    daftar_pemilik = sorted(
        p.name for p in folder_input.iterdir()
        if p.is_dir()
    )

    if not daftar_pemilik:
        print("Tidak ada subfolder pemilik di:", folder_input)
    else:
        total_berhasil = 0
        total_gagal = 0

        for pemilik in daftar_pemilik:
            folder_pemilik = folder_input / pemilik
            folder_hasil = folder_output / pemilik

            folder_hasil.mkdir(parents=True, exist_ok=True)

            daftar_file = sorted(
                p for p in folder_pemilik.iterdir()
                if p.is_file() and p.suffix.lower() in format_gambar
            )

            print(f"\nMemproses pemilik: {pemilik}")
            print("Jumlah file ditemukan:", len(daftar_file))

            for path_gambar in daftar_file:
                try:
                    with Image.open(path_gambar) as img:
                        # Mengubah gambar menjadi grayscale
                        gambar_gray = img.convert("L")

                        # Resize langsung ke 128 x 128 tanpa kanvas
                        gambar_resize = gambar_gray.resize(
                            (ukuran_target, ukuran_target),
                            Image.Resampling.LANCZOS
                        )

                        # Menyimpan hasil preprocessing
                        path_hasil = folder_hasil / (
                            path_gambar.stem + ".png"
                        )
                        gambar_resize.save(path_hasil)

                        total_berhasil += 1

                except Exception as e:
                    print("Gagal memproses:", path_gambar)
                    print("Penyebab:", e)
                    total_gagal += 1

        print("\n=== HASIL PREPROCESSING ===")
        print("Total berhasil:", total_berhasil)
        print("Total gagal:", total_gagal)
        print("Folder hasil:", folder_output.resolve())

        print("\n=== VALIDASI UKURAN ===")

        for pemilik in daftar_pemilik:
            folder_hasil = folder_output / pemilik

            if not folder_hasil.exists():
                continue

            file_hasil = sorted(folder_hasil.glob("*.png"))
            ukuran_valid = 0

            for path_hasil in file_hasil:
                with Image.open(path_hasil) as img:
                    if img.mode == "L" and img.size == (ukuran_target, ukuran_target):
                        ukuran_valid += 1

            print(
                f"{pemilik}: {ukuran_valid} dari "
                f"{len(file_hasil)} gambar valid"
            )
