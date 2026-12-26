from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Performa Akademik', page_icon='📚', layout='wide')
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'output' / 'model_regresi_linear.joblib'
PLOT_PATH = BASE / 'output' / 'actual_vs_predicted.png'

st.markdown('''<style>
.block-container {max-width: 1100px; padding-top: 2rem;}
.hero {background:linear-gradient(120deg,#102a43,#146c94); color:white; padding:2rem; border-radius:18px; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0 0 .5rem;}
.hero p {color:#e2f2ff; margin:0;}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><h1>Prediksi Performa Akademik</h1><p>Estimasi nilai ujian akhir menggunakan Regresi Linear Berganda</p></div>''', unsafe_allow_html=True)

with st.expander('Tujuan aplikasi dan cara penggunaan', expanded=True):
    st.write('Aplikasi ini membantu memperkirakan nilai ujian akhir berdasarkan kebiasaan belajar, kehadiran, penggunaan AI, tidur, dan IPK sebelumnya. Hasilnya adalah estimasi, bukan nilai aktual atau penilaian resmi.')
    st.markdown('''1. Isi variabel numerik yang tersedia pada formulir.
2. Pilih tujuan utama penggunaan AI.
3. Tekan **Prediksi nilai ujian** untuk melihat hasil.
4. Jika input numerik kosong, sistem menggunakan median data training. Periksa informasi imputasi pada hasil.''')

with st.expander('Metode pembuatan model'):
    st.markdown('''**Multiple Linear Regression (Regresi Linear Berganda)** digunakan untuk memodelkan hubungan beberapa prediktor dengan nilai ujian akhir.

- Dataset berisi 5.000 baris; 80% untuk training dan 20% untuk testing.
- Lima fitur numerik dan dua fitur dummy digunakan sebagai prediktor. ID mahasiswa tidak digunakan.
- Nilai numerik kosong diisi menggunakan median yang dipelajari dari data training. Kategori *Direct Assignment Solving* menjadi referensi.
- Model dilatih pada data training dan dievaluasi pada data testing menggunakan MAE, MSE, RMSE, dan R².
- Analisis statistik mencakup uji F, uji t, HC3, VIF, Breusch–Pagan, dan Jarque–Bera. Uji Jarque–Bera menolak normalitas residual pada taraf 5%.

Aplikasi memuat model dan imputer yang sudah disimpan, tanpa melatih ulang model saat pengguna melakukan prediksi.''')

st.subheader('Performa model')
st.caption('Hasil evaluasi testing pada eksperimen sebelumnya (bukan dihitung ulang di halaman ini).')
a,b,c,d = st.columns(4)
a.metric('R² testing', '0,8366')
b.metric('MAE', '3,8775')
c.metric('MSE', '23,2919')
d.metric('RMSE', '4,8262')
st.caption('R² testing menunjukkan sekitar 83,66% variasi nilai target pada data testing dijelaskan oleh model. MAE adalah rata-rata selisih absolut dalam poin nilai.')
if PLOT_PATH.is_file():
    st.image(str(PLOT_PATH), caption='Actual vs Predicted — perbandingan nilai aktual dan prediksi', use_container_width=True)
else:
    st.info('Grafik belum tersedia. Letakkan actual_vs_predicted.png di folder output.')

@st.cache_resource
def load_artifact(path, modified_time):
    artifact = joblib.load(path)
    required = {'model', 'imputer', 'features', 'numeric_features'}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError('Artefak belum berisi model dan imputer yang diperlukan.')
    return artifact

st.subheader('Form prediksi')
try:
    artifact = load_artifact(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except FileNotFoundError:
    st.error('Model tidak ditemukan. Letakkan model_regresi_linear.joblib di folder output.')
    st.stop()
except Exception as exc:
    st.error(f'Model gagal dimuat: {exc}')
    st.stop()
model, imputer = artifact['model'], artifact['imputer']
features, numeric_features = artifact['features'], artifact['numeric_features']
expected_numeric = ['Study_Hours_Per_Day', 'Attendance_Percentage', 'AI_Tools_Usage_Hours', 'Sleep_Hours_Per_Night', 'Previous_GPA']
expected_features = set(expected_numeric + ['X4a_Concept_Understanding', 'X4b_Summarization'])
if set(features) != expected_features or set(numeric_features) != set(expected_numeric):
    st.error('Fitur model berbeda dari fitur yang didukung aplikasi ini.')
    st.stop()
st.caption('Input numerik boleh dikosongkan. Nilai kosong diisi dengan median data training.')
with st.form('input_mahasiswa'):
    left, right = st.columns(2)
    with left:
        study = st.number_input('Jam belajar per hari', 0.0, 24.0, value=None, step=0.1, placeholder='Contoh: 5.0')
        attendance = st.number_input('Kehadiran (%)', 0.0, 100.0, value=None, step=0.1, placeholder='Contoh: 85')
        ai_hours = st.number_input('Durasi penggunaan AI (jam)', 0.0, 24.0, value=None, step=0.1, placeholder='Contoh: 1.5')
    with right:
        sleep = st.number_input('Jam tidur per malam', 0.0, 24.0, value=None, step=0.1, placeholder='Contoh: 7')
        gpa = st.number_input('IPK sebelumnya', 0.0, 4.0, value=None, step=0.01, format='%.2f', placeholder='Contoh: 3.25')
        purpose = st.selectbox('Tujuan penggunaan AI', ['Concept Understanding', 'Summarization', 'Direct Assignment Solving'])
    submitted = st.form_submit_button('Prediksi nilai ujian', use_container_width=True)
if submitted:
    data = pd.DataFrame([{
        'Study_Hours_Per_Day': study, 'Attendance_Percentage': attendance,
        'AI_Tools_Usage_Hours': ai_hours, 'Sleep_Hours_Per_Night': sleep,
        'Previous_GPA': gpa,
        'X4a_Concept_Understanding': int(purpose == 'Concept Understanding'),
        'X4b_Summarization': int(purpose == 'Summarization'),
    }])[features].copy()
    data[numeric_features] = data[numeric_features].apply(pd.to_numeric, errors='coerce')
    missing = data[numeric_features].isna().iloc[0]
    missing_names = missing[missing].index.tolist()
    try:
        data[numeric_features] = imputer.transform(data[numeric_features])
        prediction = float(model.predict(data)[0])
    except Exception as exc:
        st.error(f'Prediksi gagal: {exc}')
        st.stop()
    st.subheader('Hasil prediksi')
    st.metric('Estimasi nilai ujian akhir', f'{prediction:.2f}')
    if missing_names:
        st.info('Input kosong diisi menggunakan median training: ' + ', '.join(missing_names))
    with st.expander('Lihat data yang diproses model'):
        st.dataframe(data, use_container_width=True)
    st.caption('Prediksi dengan banyak input kosong perlu ditafsirkan lebih hati-hati.')
