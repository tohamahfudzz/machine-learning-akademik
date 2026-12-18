
import pandas as pd
from sklearn.linear_model import LinearRegression

def train_model(X_train, y_train):

    model = LinearRegression()

    model.fit(X_train, y_train)

    print("\n=== TRAINING MODEL ===")
    print("Model berhasil dilatih.")

    print("\nIntercept:", model.intercept_)

    coefficients = pd.DataFrame({
        "Variabel": X_train.columns,
        "Koefisien": model.coef_
    })

    print("\n=== KOEFISIEN REGRESI ===")
    print(coefficients.to_string(index=False))

    return model
