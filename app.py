
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Prediksi Performa Akademik",
    page_icon="🎓",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "output" / "model_regresi_linear.joblib"
PLOT_PATH = BASE / "output" / "actual_vs_predicted.png"


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.hero {
    padding: 30px;
    border-radius: 15px;
    background: linear-gradient(120deg, #172554, #2563eb);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin-bottom: 10px;
}

.hero p {
    color: #e0e7ff;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 18px;
    border-radius: 12px;
}

.stButton button {
    width: 100%;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🎓 Prediksi Performa Akademik Mahasiswa</h1>
    <p>
        Sistem prediksi nilai ujian akhir mahasiswa menggunakan
        metode Multiple Linear Regression.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 4. TUJUAN DAN PETUNJUK PENGGUNAAN
# =========================================================

with st.expander("📌 Tujuan dan Cara Penggunaan", expanded=True):

    st.markdown("""
    ### Tujuan Sistem

    Sistem ini dikembangkan untuk memperkirakan nilai ujian akhir
    mahasiswa berdasarkan beberapa faktor yang berkaitan dengan
    aktivitas dan kebiasaan belajar.

    Faktor yang digunakan meliputi:

    - Durasi belajar per hari.
    - Persentase kehadiran.
    - Durasi penggunaan AI.
    - Durasi tidur.
    - GPA sebelumnya.
    - Tujuan penggunaan AI.

    ### Cara Penggunaan

    1. Masukkan nama mahasiswa.
    2. Isi data kebiasaan belajar pada formulir.
    3. Pilih tujuan penggunaan AI.
    4. Tekan tombol **Prediksi Nilai**.
    5. Sistem akan menampilkan estimasi nilai ujian akhir.
    """)


# =========================================================
# 5. METODOLOGI PENELITIAN
# =========================================================

with st.expander("📚 Metodologi dan Informasi Model"):

    st.markdown("""
    ### Metode yang Digunakan

    Model menggunakan metode **Multiple Linear Regression**
    untuk menganalisis hubungan antara beberapa variabel independen
    dengan nilai ujian akhir mahasiswa sebagai variabel dependen.

    ### Dataset

    - Jumlah data: 5.000 mahasiswa.
    - Data pelatihan: 80% (4.000 data).
    - Data pengujian: 20% (1.000 data).
    - Pembagian data menggunakan `random_state=42`.

    ### Variabel Penelitian

    **Variabel dependen (Y):**
    - Final Exam Score.

    **Variabel independen (X):**
    - Study Hours Per Day.
    - Attendance Percentage.
    - AI Tools Usage Hours.
    - Sleep Hours Per Night.
    - Previous GPA.
    - Concept Understanding.
    - Summarization.

    Direct Assignment Solving digunakan sebagai kategori referensi
    pada variabel tujuan penggunaan AI.

    ### Preprocessing

    Penanganan missing value menggunakan
    `SimpleImputer` dengan strategi median.

    ### Pengujian Statistik

    Model juga dievaluasi menggunakan:

    - Uji F untuk pengujian model secara simultan.
    - Uji t untuk pengujian variabel secara parsial.
    - HC3 Robust Standard Errors.
    - Variance Inflation Factor (VIF).
    - Breusch-Pagan.
    - Jarque-Bera.
    """)


# =========================================================
# 6. HASIL EVALUASI MODEL
# =========================================================

st.header("📊 Performa Model")

st.caption(
    "Hasil evaluasi model berdasarkan data pengujian "
    "sebanyak 1.000 data."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("R² Score", "83,66%")
col2.metric("MAE", "3,8775")
col3.metric("MSE", "23,2919")
col4.metric("RMSE", "4,8262")

st.markdown("""
**Interpretasi:**

Nilai R² sebesar 83,66% menunjukkan bahwa model dapat menjelaskan
sekitar 83,66% variasi nilai ujian akhir pada data pengujian.
Sementara itu, RMSE sebesar 4,8262 menunjukkan besarnya kesalahan
prediksi dalam satuan nilai ujian.
""")

st.divider()


# =========================================================
# 7. VISUALISASI HASIL PREDIKSI
# =========================================================

st.header("📈 Visualisasi Actual vs Predicted")

if PLOT_PATH.exists():

    st.image(
        str(PLOT_PATH),
        caption="Perbandingan nilai aktual dan nilai hasil prediksi",
        use_container_width=True
    )

else:

    st.warning(
        "Gambar actual_vs_predicted.png tidak ditemukan "
        "di dalam folder output."
    )


st.divider()


# =========================================================
# 8. MEMUAT MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    required_keys = [
        "model",
        "imputer",
        "features",
        "numeric_features"
    ]

    for key in required_keys:

        if key not in artifact:
            raise KeyError(
                f"Komponen '{key}' tidak ditemukan dalam file model."
            )

    return artifact


try:

    artifact = load_model()

    model = artifact["model"]
    imputer = artifact["imputer"]
    features = artifact["features"]
    numeric_features = artifact["numeric_features"]

except Exception as e:

    st.error(f"Gagal memuat model: {e}")
    st.stop()


# =========================================================
# 9. FORM INPUT PREDIKSI
# =========================================================

st.header("🔍 Prediksi Nilai Mahasiswa")

st.write(
    "Masukkan informasi mahasiswa untuk memperoleh estimasi "
    "nilai ujian akhir berdasarkan model regresi yang telah dilatih."
)

with st.form("prediction_form"):

    # Nama mahasiswa
    nama = st.text_input(
        "Nama:Muh Toha Mahfudz 24670113,Dionisius Kristian Rionaldo 24670124",
        placeholder="Masukkan nama mahasiswa"
    )

    st.markdown("### Data Akademik dan Kebiasaan Belajar")

    left, right = st.columns(2)

    with left:

        study_hours = st.number_input(
            "Durasi Belajar per Hari (jam)",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )

        attendance = st.number_input(
            "Persentase Kehadiran (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0
        )

        ai_hours = st.number_input(
            "Durasi Penggunaan AI per Hari (jam)",
            min_value=0.0,
            max_value=24.0,
            value=1.0,
            step=0.5
        )

    with right:

        sleep_hours = st.number_input(
            "Durasi Tidur per Malam (jam)",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )

        previous_gpa = st.number_input(
            "Previous GPA",
            min_value=0.0,
            max_value=4.0,
            value=3.0,
            step=0.01
        )

        ai_purpose = st.selectbox(
            "Tujuan Penggunaan AI",
            [
                "Concept Understanding",
                "Summarization",
                "Direct Assignment Solving"
            ]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🚀 Prediksi Nilai",
        use_container_width=True
    )


# =========================================================
# 10. PROSES PREDIKSI
# =========================================================

if submitted:

    # Validasi nama
    if not nama.strip():

        st.warning(
            "Silakan masukkan nama mahasiswa terlebih dahulu."
        )
        st.stop()

    # Membentuk data input sesuai fitur model
    data = pd.DataFrame([{

        "Study_Hours_Per_Day": study_hours,

        "Attendance_Percentage": attendance,

        "AI_Tools_Usage_Hours": ai_hours,

        "Sleep_Hours_Per_Night": sleep_hours,

        "Previous_GPA": previous_gpa,

        "X4a_Concept_Understanding":
            1 if ai_purpose == "Concept Understanding" else 0,

        "X4b_Summarization":
            1 if ai_purpose == "Summarization" else 0

    }])

    # Memastikan urutan fitur sama dengan saat training
    data = data[features]

    # Penanganan missing value dengan imputer tersimpan
    data[numeric_features] = imputer.transform(
        data[numeric_features]
    )

    # Prediksi
    prediction = model.predict(data)[0]

    # Membatasi hasil agar tetap dalam rentang nilai 0-100
    prediction = max(0, min(100, prediction))


    # =====================================================
    # 11. MENAMPILKAN HASIL
    # =====================================================

    st.divider()

    st.subheader("🎯 Hasil Prediksi")

    st.write(f"**Nama Mahasiswa:** {nama.strip()}")

    st.metric(
        label="Estimasi Nilai Ujian Akhir",
        value=f"{prediction:.2f}"
    )

    if prediction >= 85:

        st.success(
            "Estimasi nilai berada pada kategori sangat baik."
        )

    elif prediction >= 70:

        st.info(
            "Estimasi nilai berada pada kategori baik."
        )

    elif prediction >= 55:

        st.warning(
            "Estimasi nilai berada pada kategori cukup."
        )

    else:

        st.error(
            "Estimasi nilai berada pada kategori rendah."
        )

    st.caption(
        "Hasil merupakan estimasi berdasarkan pola data "
        "yang dipelajari model, bukan nilai ujian aktual."
    )


    # =====================================================
    # 12. DETAIL DATA YANG DIPROSES
    # =====================================================

    with st.expander("Lihat Detail Data yang Digunakan"):

        st.dataframe(
            data,
            use_container_width=True
        )

        st.write("**Tujuan penggunaan AI:**", ai_purpose)

