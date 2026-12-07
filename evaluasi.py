from pathlib import Path
import pandas as pd
from openpyxl.utils import get_column_letter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

BASE_DIR = Path(__file__).resolve().parent
FILE_HASIL_PCA_NBC = BASE_DIR / "hasil_perhitungan_pca_nbc" / "hasil_perhitungan_pca_nbc.xlsx"
SHEET_PREDIKSI = "Perbandingan Probabilitas"
FOLDER_OUTPUT = BASE_DIR / "hasil_evaluasi"
FILE_EXCEL = FOLDER_OUTPUT / "hasil_evaluasi.xlsx"


def hitung_metrik(y_asli, y_prediksi, labels):
    acc = accuracy_score(y_asli, y_prediksi)
    prec_macro = precision_score(y_asli, y_prediksi, labels=labels, average="macro", zero_division=0)
    rec_macro = recall_score(y_asli, y_prediksi, labels=labels, average="macro", zero_division=0)
    f1_macro = f1_score(y_asli, y_prediksi, labels=labels, average="macro", zero_division=0)

    ringkasan = pd.DataFrame([{
        "Accuracy": acc,
        "Precision_macro": prec_macro,
        "Recall_macro": rec_macro,
        "F1_macro": f1_macro
    }])
    cm = confusion_matrix(y_asli, y_prediksi, labels=labels)
    df_cm = pd.DataFrame(cm, index=[f"Aktual_{x}" for x in labels], columns=[f"Prediksi_{x}" for x in labels])
    laporan = pd.DataFrame(classification_report(
        y_asli, y_prediksi, labels=labels, output_dict=True, zero_division=0
    )).T

    # Rincian TP, FP, FN, TN serta Precision, Recall, F1-score per kelas + Macro Average
    total_sampel = int(cm.sum())
    prec_per_kelas = precision_score(y_asli, y_prediksi, labels=labels, average=None, zero_division=0)
    rec_per_kelas = recall_score(y_asli, y_prediksi, labels=labels, average=None, zero_division=0)
    f1_per_kelas = f1_score(y_asli, y_prediksi, labels=labels, average=None, zero_division=0)

    baris_detail = []
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(total_sampel - (tp + fp + fn))
        baris_detail.append({
            "Kelas": label,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Support": int(cm[i, :].sum()),
            "Precision": float(prec_per_kelas[i]),
            "Recall": float(rec_per_kelas[i]),
            "F1_Score": float(f1_per_kelas[i])
        })

    baris_detail.append({
        "Kelas": "Macro Average",
        "TP": sum(b["TP"] for b in baris_detail),
        "FP": sum(b["FP"] for b in baris_detail),
        "FN": sum(b["FN"] for b in baris_detail),
        "TN": sum(b["TN"] for b in baris_detail),
        "Support": total_sampel,
        "Precision": float(prec_macro),
        "Recall": float(rec_macro),
        "F1_Score": float(f1_macro)
    })
    baris_detail.append({
        "Kelas": "Accuracy",
        "TP": int(cm.trace()),
        "FP": None,
        "FN": None,
        "TN": None,
        "Support": total_sampel,
        "Precision": float(acc),
        "Recall": float(acc),
        "F1_Score": float(acc)
    })
    df_detail = pd.DataFrame(baris_detail)
    return ringkasan, df_cm, laporan, df_detail


def main():
    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    if not FILE_HASIL_PCA_NBC.exists():
        raise FileNotFoundError("Jalankan pca_nbc.py terlebih dahulu.")

    df = pd.read_excel(FILE_HASIL_PCA_NBC, sheet_name=SHEET_PREDIKSI)
    kolom_wajib = {"pemilik_asli", "prediksi_HOG_PCA_NBC"}
    if not kolom_wajib.issubset(df.columns):
        raise ValueError(f"Kolom prediksi tidak lengkap: {kolom_wajib - set(df.columns)}")

    y_asli = df["pemilik_asli"].astype(str)
    labels = sorted(y_asli.unique())
    y_pred = df["prediksi_HOG_PCA_NBC"].astype(str)
    metrik, cm, laporan, detail = hitung_metrik(y_asli, y_pred, labels)

    with pd.ExcelWriter(FILE_EXCEL, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data Prediksi", index=False)
        metrik.to_excel(writer, sheet_name="Metrik_HOG_PCA_NBC", index=False)
        cm.to_excel(writer, sheet_name="Confusion_HOG_PCA_NBC")
        detail.to_excel(writer, sheet_name="Detail_Kelas_HOG_PCA_NBC", index=False)
        laporan.to_excel(writer, sheet_name="Laporan_HOG_PCA_NBC")

        # Rumus Excel aktif agar asal angka TP, FP, FN, TN, Precision, Recall, F1, Accuracy terlihat jelas
        n_data = len(df) + 1
        n_kelas = len(labels)
        col_aktual = get_column_letter(list(df.columns).index("pemilik_asli") + 1)
        col_prediksi = get_column_letter(list(df.columns).index("prediksi_HOG_PCA_NBC") + 1)
        col_cm_akhir = get_column_letter(1 + n_kelas)

        ws_cm = writer.sheets["Confusion_HOG_PCA_NBC"]
        for i, lbl_asli in enumerate(labels):
            for j, lbl_pred in enumerate(labels):
                ws_cm.cell(
                    row=2 + i,
                    column=2 + j,
                    value=f"=COUNTIFS('Data Prediksi'!${col_aktual}$2:${col_aktual}${n_data},\"{lbl_asli}\",'Data Prediksi'!${col_prediksi}$2:${col_prediksi}${n_data},\"{lbl_pred}\")"
                )

        ws_det = writer.sheets["Detail_Kelas_HOG_PCA_NBC"]
        for i in range(n_kelas):
            r = 2 + i
            col_c = get_column_letter(2 + i)
            ws_det.cell(row=r, column=2, value=f"=Confusion_HOG_PCA_NBC!{col_c}{r}")
            ws_det.cell(row=r, column=3, value=f"=SUM(Confusion_HOG_PCA_NBC!{col_c}$2:{col_c}${n_kelas + 1})-B{r}")
            ws_det.cell(row=r, column=4, value=f"=SUM(Confusion_HOG_PCA_NBC!$B{r}:${col_cm_akhir}{r})-B{r}")
            ws_det.cell(row=r, column=5, value=f"=SUM(Confusion_HOG_PCA_NBC!$B$2:${col_cm_akhir}${n_kelas + 1})-(B{r}+C{r}+D{r})")
            ws_det.cell(row=r, column=6, value=f"=B{r}+D{r}")
            ws_det.cell(row=r, column=7, value=f"=IF((B{r}+C{r})=0,0,B{r}/(B{r}+C{r}))")
            ws_det.cell(row=r, column=8, value=f"=IF((B{r}+D{r})=0,0,B{r}/(B{r}+D{r}))")
            ws_det.cell(row=r, column=9, value=f"=IF((G{r}+H{r})=0,0,2*G{r}*H{r}/(G{r}+H{r}))")

        r_macro = 2 + n_kelas
        r_acc = r_macro + 1
        for col_sum in range(2, 7):
            c_let = get_column_letter(col_sum)
            ws_det.cell(row=r_macro, column=col_sum, value=f"=SUM({c_let}2:{c_let}{n_kelas + 1})")
        ws_det.cell(row=r_macro, column=7, value=f"=AVERAGE(G2:G{n_kelas + 1})")
        ws_det.cell(row=r_macro, column=8, value=f"=AVERAGE(H2:H{n_kelas + 1})")
        ws_det.cell(row=r_macro, column=9, value=f"=AVERAGE(I2:I{n_kelas + 1})")

        ws_det.cell(row=r_acc, column=2, value=f"=SUM(B2:B{n_kelas + 1})")
        ws_det.cell(row=r_acc, column=6, value=f"=SUM(F2:F{n_kelas + 1})")
        ws_det.cell(row=r_acc, column=7, value=f"=B{r_acc}/F{r_acc}")
        ws_det.cell(row=r_acc, column=8, value=f"=B{r_acc}/F{r_acc}")
        ws_det.cell(row=r_acc, column=9, value=f"=B{r_acc}/F{r_acc}")

        ws_met = writer.sheets["Metrik_HOG_PCA_NBC"]
        ws_met.cell(row=2, column=1, value=f"=Detail_Kelas_HOG_PCA_NBC!G{r_acc}")
        ws_met.cell(row=2, column=2, value=f"=Detail_Kelas_HOG_PCA_NBC!G{r_macro}")
        ws_met.cell(row=2, column=3, value=f"=Detail_Kelas_HOG_PCA_NBC!H{r_macro}")
        ws_met.cell(row=2, column=4, value=f"=Detail_Kelas_HOG_PCA_NBC!I{r_macro}")

    print("HASIL EVALUASI DATA UJI (HOG + PCA + NBC)")
    for kolom, nilai in metrik.iloc[0].items():
        print(f"{kolom}: {nilai*100:.2f}%")
    print("Confusion matrix:")
    print(cm)
    print("Rincian TP, FP, FN, TN per kelas:")
    print(detail.to_string(index=False))
    print(f"\nFile evaluasi tersimpan: {FILE_EXCEL}")


if __name__ == "__main__":
    main()
