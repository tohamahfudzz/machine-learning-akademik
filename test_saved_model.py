
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_loader import load_data
from preprocessing import preprocess_data


def test_saved_model():

    print("\n================================")
    print("       PENGUJIAN MODEL TERSIMPAN")
    print("================================")

    # 1. Memeriksa file model
    model_path = "output/model_regresi_linear.joblib"

    if not os.path.exists(model_path):
        print("Model tidak ditemukan:", model_path)
        return

    # 2. Memuat model tanpa training ulang
    artifact = joblib.load(model_path)

    model = artifact["model"]
    features = artifact["features"]

    print("\nModel berhasil dimuat.")
    print("Jumlah fitur:", len(features))

    # 3. Memuat dataset dan melakukan preprocessing
    df = load_data()

    X_train, X_test, y_train, y_test = preprocess_data(df)

    # 4. Memastikan fitur sesuai dengan model
    X_test = X_test[features]

    # 5. Melakukan prediksi menggunakan model tersimpan
    y_pred = model.predict(X_test)

    # 6. Menghitung evaluasi
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\n=== HASIL PENGUJIAN MODEL TERSIMPAN ===")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")
    print(f"R2 (%) : {r2 * 100:.2f}%")

    # 7. Menyimpan hasil prediksi
    hasil = pd.DataFrame({
        "Nilai_Aktual": y_test.to_numpy(),
        "Nilai_Prediksi": y_pred,
        "Residual": y_test.to_numpy() - y_pred
    })

    os.makedirs("output", exist_ok=True)

    hasil.to_csv(
        "output/pengujian_model_tersimpan.csv",
        index=False
    )

    print("\nPengujian model tersimpan selesai.")
    print("Hasil disimpan di output/pengujian_model_tersimpan.csv")


if __name__ == "__main__":
    test_saved_model()
