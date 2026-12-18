
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split


def test_missing_values():

    print("\n=== PENGUJIAN MISSING VALUE ===")

    # Membaca dataset asli
    df = pd.read_excel("data/student_performance.xlsx")

    numeric_features = [
        "Study_Hours_Per_Day",
        "Attendance_Percentage",
        "AI_Tools_Usage_Hours",
        "Sleep_Hours_Per_Night",
        "Previous_GPA"
    ]

    features = [
        "Study_Hours_Per_Day",
        "Attendance_Percentage",
        "AI_Tools_Usage_Hours",
        "Sleep_Hours_Per_Night",
        "Previous_GPA",
        "X4a_Concept_Understanding",
        "X4b_Summarization"
    ]

    X = df[features].copy()

    # Menggunakan pembagian data yang sama dengan training
    X_train, X_test = train_test_split(
        X,
        test_size=0.2,
        random_state=42
    )

    # Memuat imputer yang sudah disimpan bersama model
    artifact = joblib.load(
        "output/model_regresi_linear.joblib"
    )

    imputer = artifact["imputer"]

    # Mengambil 5 data testing sebagai sampel
    sample = X_test.head(5).copy()

    # Membuat nilai kosong secara sengaja
    sample.iloc[0, sample.columns.get_loc("Study_Hours_Per_Day")] = None
    sample.iloc[1, sample.columns.get_loc("Attendance_Percentage")] = None
    sample.iloc[2, sample.columns.get_loc("AI_Tools_Usage_Hours")] = None
    sample.iloc[3, sample.columns.get_loc("Sleep_Hours_Per_Night")] = None
    sample.iloc[4, sample.columns.get_loc("Previous_GPA")] = None

    print("\n=== DATA SEBELUM IMPUTASI ===")
    print(sample)

    # Mengisi nilai kosong menggunakan median training
    sample[numeric_features] = imputer.transform(
        sample[numeric_features]
    )

    print("\n=== DATA SETELAH IMPUTASI ===")
    print(sample)

    print("\n=== MEDIAN DARI DATA TRAINING ===")

    for feature, median in zip(
        numeric_features,
        imputer.statistics_
    ):
        print(f"{feature}: {median:.4f}")

    # Menguji prediksi setelah imputasi
    model = artifact["model"]
    predictions = model.predict(sample)

    print("\n=== HASIL PREDIKSI ===")
    print(predictions)

    print("\nPengujian missing value berhasil.")


if __name__ == "__main__":
    test_missing_values()
