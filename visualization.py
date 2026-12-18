
import os
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


def visualize_model(y_test, y_pred, X_test):

    # Membuat folder output jika belum tersedia
    os.makedirs("output", exist_ok=True)

    # Menghitung residual
    residuals = y_test - y_pred

    # Menggabungkan hasil aktual dan prediksi
    hasil_prediksi = pd.DataFrame({
        "Nilai_Aktual": y_test.values,
        "Nilai_Prediksi": y_pred,
        "Residual": residuals.values
    })

    # Menyimpan hasil prediksi ke CSV
    hasil_prediksi.to_csv(
        "output/hasil_prediksi.csv",
        index=False
    )

    print("\n================================")
    print("       VISUALISASI MODEL")
    print("================================")

    # =====================================
    # 1. ACTUAL VS PREDICTED
    # =====================================

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.5
    )

    nilai_min = min(y_test.min(), y_pred.min())
    nilai_max = max(y_test.max(), y_pred.max())

    plt.plot(
        [nilai_min, nilai_max],
        [nilai_min, nilai_max],
        linestyle="--"
    )

    plt.xlabel("Nilai Aktual")
    plt.ylabel("Nilai Prediksi")
    plt.title("Actual vs Predicted")

    plt.tight_layout()
    plt.savefig("output/actual_vs_predicted.png")
    plt.show()

    # =====================================
    # 2. RESIDUAL PLOT
    # =====================================

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.5
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Nilai Prediksi")
    plt.ylabel("Residual")
    plt.title("Residual Plot")

    plt.tight_layout()
    plt.savefig("output/residual_plot.png")
    plt.show()

    # =====================================
    # 3. HISTOGRAM RESIDUAL
    # =====================================

    plt.figure(figsize=(8, 6))

    plt.hist(
        residuals,
        bins=30,
        edgecolor="black"
    )

    plt.xlabel("Residual")
    plt.ylabel("Frekuensi")
    plt.title("Histogram Residual")

    plt.tight_layout()
    plt.savefig("output/histogram_residual.png")
    plt.show()

    # =====================================
    # 4. Q-Q PLOT
    # =====================================

    plt.figure(figsize=(8, 6))

    sm.qqplot(
        residuals,
        line="45",
        fit=True
    )

    plt.title("Q-Q Plot Residual")
    plt.tight_layout()
    plt.savefig("output/qq_plot.png")
    plt.show()

    # =====================================
    # 5. SCATTER PLOT SETIAP VARIABEL
    # =====================================

    fitur_numerik = [
        "Study_Hours_Per_Day",
        "Attendance_Percentage",
        "AI_Tools_Usage_Hours",
        "Sleep_Hours_Per_Night",
        "Previous_GPA"
    ]

    for fitur in fitur_numerik:

        plt.figure(figsize=(8, 6))

        plt.scatter(
            X_test[fitur],
            y_test,
            alpha=0.5
        )

        plt.xlabel(fitur)
        plt.ylabel("Final Exam Score")
        plt.title(f"{fitur} vs Final Exam Score")

        plt.tight_layout()

        nama_file = fitur.lower() + "_scatter.png"

        plt.savefig(
            "output/" + nama_file
        )

        plt.show()

    print("\nVisualisasi berhasil dibuat.")
    print("Hasil disimpan di folder output.")
