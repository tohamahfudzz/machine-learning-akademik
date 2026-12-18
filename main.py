
import os

from data_loader import load_data
from preprocessing import preprocess_data
from training import train_model
from evaluation import evaluate_model
from statistical_test import statistical_analysis
from visualization import visualize_model
from model_saver import save_model


def main():

    os.makedirs("output", exist_ok=True)

    df = load_data()

    X_train, X_test, y_train, y_test, imputer = preprocess_data(df)

    model = train_model(X_train, y_train)

    y_pred = evaluate_model(model, X_test, y_test)

    statistical_analysis(X_train, y_train)

    visualize_model(y_test, y_pred, X_test)

    save_model(model, X_train, imputer)


if __name__ == "__main__":
    main()
