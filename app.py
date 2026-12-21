
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Machine Learning Akademik",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 MACHINE LEARNING AKADEMIK")

st.write("Selamat datang di aplikasi Machine Learning Akademik!")

st.success("Streamlit berhasil dijalankan!")

st.sidebar.title("Menu Utama")

menu = st.sidebar.radio(
    "Pilih Menu",
    ["Dashboard", "Dataset", "Machine Learning", "Prediksi"]
)

if menu == "Dashboard":
    st.header("Dashboard")
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Mahasiswa", "0")
    col2.metric("Dataset", "Belum Ada")
    col3.metric("Model", "Belum Dilatih")

elif menu == "Dataset":
    st.header("Upload Dataset")

    file = st.file_uploader(
        "Upload file CSV",
        type=["csv"]
    )

    if file:
        df = pd.read_csv(file)
        st.dataframe(df, use_container_width=True)

elif menu == "Machine Learning":
    st.header("Machine Learning")
    st.info("Fitur training model akan ditambahkan.")

elif menu == "Prediksi":
    st.header("Prediksi Akademik")
    st.info("Fitur prediksi akan ditambahkan.")
