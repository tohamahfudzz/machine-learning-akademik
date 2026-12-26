
import pandas as pd

def load_data():
    file_path = "data/student_performance.xlsx"

    df = pd.read_excel(file_path)

    print("=== INFORMASI DATASET ===")
    print("Jumlah baris:", df.shape[0])
    print("Jumlah kolom:", df.shape[1])

    return df
