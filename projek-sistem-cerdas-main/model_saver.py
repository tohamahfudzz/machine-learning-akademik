
import os
import joblib


def save_model(model, X_train, imputer):

    os.makedirs("output", exist_ok=True)

    model_artifact = {
        "model": model,
        "imputer": imputer,
        "features": list(X_train.columns),
        "numeric_features": [
            "Study_Hours_Per_Day",
            "Attendance_Percentage",
            "AI_Tools_Usage_Hours",
            "Sleep_Hours_Per_Night",
            "Previous_GPA"
        ]
    }

    joblib.dump(
        model_artifact,
        "output/model_regresi_linear.joblib"
    )

    print("\n=== PENYIMPANAN MODEL ===")
    print("Model dan imputer berhasil disimpan.")
    print("Lokasi: output/model_regresi_linear.joblib")
    print("Jumlah fitur:", len(X_train.columns))
