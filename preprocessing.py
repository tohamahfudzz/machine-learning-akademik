
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


def preprocess_data(df):

    numeric_features = [
        "Study_Hours_Per_Day",
        "Attendance_Percentage",
        "AI_Tools_Usage_Hours",
        "Sleep_Hours_Per_Night",
        "Previous_GPA"
    ]

    dummy_features = [
        "X4a_Concept_Understanding",
        "X4b_Summarization"
    ]

    features = numeric_features + dummy_features

    X = df[features].copy()
    y = df["Final_Exam_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Imputer hanya mempelajari median dari data training
    imputer = SimpleImputer(strategy="median")

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[numeric_features] = imputer.fit_transform(
        X_train[numeric_features]
    )

    # Data testing menggunakan median dari data training
    X_test[numeric_features] = imputer.transform(
        X_test[numeric_features]
    )

    print("\n=== PREPROCESSING ===")
    print("Data training:", len(X_train))
    print("Data testing:", len(X_test))
    print("\nMedian hasil pembelajaran imputer:")

    for feature, median in zip(numeric_features, imputer.statistics_):
        print(f"{feature}: {median:.4f}")

    return X_train, X_test, y_train, y_test, imputer
