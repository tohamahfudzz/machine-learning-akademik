
import os
import joblib
import pandas as pd


def predict_new_data(data):

    model_path = "output/model_regresi_linear.joblib"

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model belum ditemukan. Jalankan main.py terlebih dahulu.")

    artifact = joblib.load(model_path)

    model = artifact["model"]
    imputer = artifact["imputer"]
    features = artifact["features"]
    numeric_features = artifact["numeric_features"]

    # Pastikan semua kolom yang dibutuhkan tersedia
    missing_columns = [
        col for col in features if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom berikut belum tersedia: {missing_columns}"
        )

    # Ambil fitur sesuai urutan saat training
    X_new = data[features].copy()

    # Isi nilai kosong menggunakan median dari data training
    X_new[numeric_features] = imputer.transform(
        X_new[numeric_features]
    )

    # Lakukan prediksi
    predictions = model.predict(X_new)

    return predictions


if __name__ == "__main__":

    data_baru = pd.read_excel("data/data_baru.xlsx")

    hasil = predict_new_data(data_baru)

    data_baru["Prediksi_Final_Exam_Score"] = hasil

    os.makedirs("output", exist_ok=True)

    data_baru.to_excel(
        "output/prediksi_data_baru.xlsx",
        index=False
    )

    print("\nPrediksi berhasil dibuat.")
    print("Hasil: output/prediksi_data_baru.xlsx")
