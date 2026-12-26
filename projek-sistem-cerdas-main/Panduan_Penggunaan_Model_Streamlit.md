# Panduan Menggunakan Kembali Model Regresi Linear Berganda

Dokumen ini menjelaskan cara menggunakan model yang sudah dilatih, termasuk cara membuat antarmuka prediksi menggunakan **Streamlit**.

## 1. Apakah model sudah bisa digunakan kembali?

**Ya.** Model dapat digunakan kembali selama file berikut tersedia:

```text
output/model_regresi_linear.joblib
```

File tersebut menyimpan:
- `model`: model `LinearRegression` yang sudah dilatih.
- `imputer`: `SimpleImputer` yang menyimpan median dari data training.
- `features`: urutan nama fitur yang digunakan model.
- `numeric_features`: fitur numerik yang perlu diproses oleh imputer.

Saat aplikasi melakukan prediksi, model **tidak dilatih ulang**. Aplikasi hanya memuat file `.joblib`, memproses input, lalu menjalankan `model.predict()`.

> Penting: file `.joblib` yang digunakan harus merupakan versi terbaru yang dibuat setelah `model_saver.py` diperbarui untuk menyimpan `imputer`. Jika belum, jalankan `python main.py` sekali lagi.

## 2. Struktur folder yang disarankan

Tambahkan `app.py` di folder utama proyek:

```text
Regresi_Linear/
│
├── data/
│   └── student_performance.xlsx
│
├── output/
│   └── model_regresi_linear.joblib
│
├── app.py
├── main.py
├── data_loader.py
├── preprocessing.py
├── training.py
├── evaluation.py
├── statistical_test.py
├── visualization.py
├── model_saver.py
├── predict.py
└── requirements.txt
```

Untuk menjalankan aplikasi prediksi, `student_performance.xlsx` tidak wajib dibaca. Aplikasi cukup membutuhkan file model `.joblib`.

## 3. Cara kerja prediksi

Model menggunakan tujuh fitur:

| Fitur | Input dari pengguna |
|---|---|
| `Study_Hours_Per_Day` | Jam belajar per hari |
| `Attendance_Percentage` | Persentase kehadiran |
| `AI_Tools_Usage_Hours` | Jam penggunaan AI per hari |
| `Sleep_Hours_Per_Night` | Jam tidur per malam |
| `Previous_GPA` | IPK sebelumnya |
| `X4a_Concept_Understanding` | Dibentuk dari pilihan tujuan penggunaan AI |
| `X4b_Summarization` | Dibentuk dari pilihan tujuan penggunaan AI |

Fitur `X4c_Direct_Assignment_Solving` adalah kategori referensi, sehingga tidak dimasukkan sebagai kolom input model.

Aplikasi akan menyediakan tiga pilihan tujuan penggunaan AI:
- Concept Understanding: `X4a=1`, `X4b=0`.
- Summarization: `X4a=0`, `X4b=1`.
- Direct Assignment Solving: `X4a=0`, `X4b=0`.

Dengan demikian, pengguna tidak perlu memasukkan nilai dummy secara manual.

Alur aplikasi:

1. Memuat `model_regresi_linear.joblib`.
2. Menerima lima input numerik dan satu pilihan tujuan AI.
3. Membentuk tujuh fitur dengan nama dan urutan yang sesuai.
4. Mengisi nilai numerik yang kosong menggunakan median dari data training yang tersimpan di `imputer`.
5. Mengirim data ke model untuk diprediksi.
6. Menampilkan estimasi `Final_Exam_Score`.

Pada antarmuka Streamlit di bawah ini, seluruh input dibuat wajib diisi. Imputer tetap digunakan sebagai bagian dari pipeline prediksi agar mekanisme pemrosesan sama dengan saat model disiapkan. Jika kelak input opsional diperbolehkan, nilai kosong akan diisi dengan median training.

## 4. Membuat aplikasi Streamlit

Buat file baru bernama `app.py`, lalu salin kode berikut.

```python
import os
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = "output/model_regresi_linear.joblib"


@st.cache_resource
def load_model_artifact():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Jalankan python main.py terlebih dahulu."
        )

    artifact = joblib.load(MODEL_PATH)

    required_keys = {
        "model",
        "imputer",
        "features",
        "numeric_features"
    }

    missing_keys = required_keys - set(artifact.keys())

    if missing_keys:
        raise KeyError(
            "File model belum menyimpan komponen berikut: "
            + ", ".join(sorted(missing_keys))
            + ". Jalankan ulang python main.py menggunakan "
              "model_saver.py versi terbaru."
        )

    return artifact


st.set_page_config(
    page_title="Prediksi Performa Akademik",
    page_icon="📚",
    layout="centered"
)

st.title("Prediksi Performa Akademik Mahasiswa")
st.write(
    "Masukkan informasi kebiasaan belajar mahasiswa untuk "
    "memperoleh estimasi nilai ujian akhir dari model "
    "Multiple Linear Regression."
)

try:
    artifact = load_model_artifact()
    model = artifact["model"]
    imputer = artifact["imputer"]
    features = artifact["features"]
    numeric_features = artifact["numeric_features"]

except Exception as error:
    st.error(str(error))
    st.stop()


st.subheader("Input Data Mahasiswa")

with st.form("prediction_form"):

    study_hours = st.number_input(
        "Jam belajar per hari",
        min_value=0.0,
        max_value=24.0,
        value=4.5,
        step=0.5
    )

    attendance = st.number_input(
        "Persentase kehadiran (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0,
        step=1.0
    )

    ai_hours = st.number_input(
        "Jam penggunaan AI per hari",
        min_value=0.0,
        max_value=24.0,
        value=1.0,
        step=0.5
    )

    sleep_hours = st.number_input(
        "Jam tidur per malam",
        min_value=0.0,
        max_value=24.0,
        value=7.0,
        step=0.5
    )

    previous_gpa = st.number_input(
        "IPK sebelumnya",
        min_value=0.0,
        max_value=4.0,
        value=3.0,
        step=0.01,
        format="%.2f"
    )

    ai_purpose = st.selectbox(
        "Tujuan utama penggunaan AI",
        [
            "Concept Understanding",
            "Summarization",
            "Direct Assignment Solving"
        ]
    )

    submitted = st.form_submit_button(
        "Prediksi Nilai Ujian",
        use_container_width=True
    )


if submitted:

    # Bentuk fitur dummy sesuai kategori referensi model.
    x4a = 1 if ai_purpose == "Concept Understanding" else 0
    x4b = 1 if ai_purpose == "Summarization" else 0

    input_data = pd.DataFrame([{
        "Study_Hours_Per_Day": study_hours,
        "Attendance_Percentage": attendance,
        "AI_Tools_Usage_Hours": ai_hours,
        "Sleep_Hours_Per_Night": sleep_hours,
        "Previous_GPA": previous_gpa,
        "X4a_Concept_Understanding": x4a,
        "X4b_Summarization": x4b
    }])

    # Pastikan fitur tersedia dan urutannya sama seperti saat training.
    input_data = input_data[features]

    # Terapkan median dari data training yang tersimpan.
    input_data[numeric_features] = imputer.transform(
        input_data[numeric_features]
    )

    # Model hanya melakukan prediksi; tidak ada proses fit ulang.
    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Hasil Prediksi")

    st.metric(
        label="Estimasi Final Exam Score",
        value=f"{prediction:.2f}"
    )

    st.caption(
        "Nilai ini merupakan estimasi model, bukan nilai ujian "
        "aktual atau jaminan hasil akademik."
    )

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(input_data, use_container_width=True)
```

### Catatan rentang input

Rentang pada `number_input` di atas merupakan batas praktis untuk jam dalam sehari, persentase kehadiran, dan skala IPK 0–4. Sebelum aplikasi digunakan secara resmi, cocokkan batas tersebut dengan rentang nilai aktual pada dataset dan definisi variabel sumber. Jangan memasukkan data di luar cakupan yang masuk akal atau jauh dari data yang digunakan saat training.

## 5. Memasang Streamlit

Aktifkan virtual environment jika proyek menggunakan virtual environment. Contoh di Windows:

```powershell
.venv\Scripts\activate
```

Jika belum memasang Streamlit:

```bash
pip install streamlit
```

Simpan dependensi proyek ke `requirements.txt`. Pastikan minimal memuat paket yang memang digunakan proyek:

```text
pandas
numpy
scikit-learn
statsmodels
matplotlib
seaborn
openpyxl
joblib
streamlit
```

Jika proyek tidak menggunakan salah satu paket di atas, paket tersebut boleh dihapus dari daftar. Untuk reproduksibilitas, versi pustaka sebaiknya dikunci setelah lingkungan proyek sudah stabil.

## 6. Menjalankan aplikasi

Pastikan terminal berada di folder utama proyek, yaitu folder yang berisi `app.py`.

Jalankan:

```bash
streamlit run app.py
```

Streamlit biasanya akan membuka aplikasi di browser. Jika tidak terbuka otomatis, salin alamat lokal yang ditampilkan terminal, biasanya:

```text
http://localhost:8501
```

Masukkan data pada formulir, pilih tujuan penggunaan AI, lalu tekan **Prediksi Nilai Ujian**.

## 7. Apakah aplikasi melakukan training ulang?

Tidak. Perbedaan proses training dan prediksi:

| Proses training (`main.py`) | Proses prediksi (`app.py`) |
|---|---|
| Membaca dataset training | Memuat file `.joblib` |
| Membagi data training dan testing | Menerima input pengguna |
| Mempelajari median dengan `imputer.fit_transform()` | Menggunakan median tersimpan dengan `imputer.transform()` |
| Melatih model dengan `model.fit()` | Menghasilkan prediksi dengan `model.predict()` |
| Menyimpan model dan imputer | Menampilkan hasil prediksi |

Jadi, training cukup dilakukan ketika ingin memperbarui model. Pengguna aplikasi Streamlit dapat melakukan prediksi berkali-kali tanpa melatih model lagi.

## 8. Hal yang perlu diperhatikan

1. **Jangan mengubah nama fitur.** Nama dan urutan fitur harus sesuai dengan model yang disimpan.
2. **Kategori AI harus sesuai pengkodean training.** `Direct Assignment Solving` merupakan kategori referensi (`X4a=0`, `X4b=0`).
3. **Jangan menghitung median ulang dari input pengguna.** Selalu gunakan objek `imputer` yang tersimpan.
4. **Jaga kompatibilitas pustaka.** Sebaiknya gunakan versi scikit-learn yang sama atau kompatibel dengan versi saat model disimpan, karena file joblib/pickle tidak dijamin kompatibel lintas versi.
5. **Jaga keamanan file model.** File joblib berasal dari proses Python pickle dan hanya boleh dimuat jika sumbernya tepercaya.
6. **Prediksi bukan hubungan sebab-akibat.** Hasil model merupakan estimasi berdasarkan pola pada dataset, bukan bukti bahwa perubahan satu variabel pasti menyebabkan perubahan nilai ujian.
7. **Perhatikan batas generalisasi.** Akurasi pada data testing tidak menjamin performa yang sama untuk semua populasi atau data baru.

## 9. Checklist sebelum aplikasi digunakan

- [ ] `output/model_regresi_linear.joblib` tersedia.
- [ ] File model berisi `model`, `imputer`, `features`, dan `numeric_features`.
- [ ] `app.py` berada di folder utama proyek.
- [ ] Streamlit sudah terpasang.
- [ ] Aplikasi dapat dijalankan dengan `streamlit run app.py`.
- [ ] Prediksi berhasil ditampilkan setelah formulir dikirim.
- [ ] Hasil prediksi dipahami sebagai estimasi, bukan nilai aktual.

---

**Kesimpulan:** model regresi yang sudah dilatih dapat digunakan kembali melalui Streamlit. File `.joblib` menyimpan model beserta median imputasi dari data training. Aplikasi hanya perlu memuat artefak tersebut, menerima input pengguna, memproses fitur, dan menjalankan prediksi tanpa training ulang.
