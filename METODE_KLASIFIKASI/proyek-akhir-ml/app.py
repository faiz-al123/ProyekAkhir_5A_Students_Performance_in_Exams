import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Test Preparation Course', layout='centered')

# Selalu mencari berkas artefak di folder yang sama dengan app.py,
# termasuk saat dijalankan di Streamlit Community Cloud.
FOLDER_APP = Path(__file__).resolve().parent


@st.cache_resource
def muat_artefak():
    """Memuat pipeline dan metadata sekali saja."""
    model = joblib.load(FOLDER_APP / 'model_terpilih.joblib')
    with open(FOLDER_APP / 'metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_artefak()

st.title('Prediksi Test Preparation Course')
st.caption(
    f"Model: {meta['nama_model']} · dilatih {meta['tanggal_dibuat']} · "
    f"scikit-learn {meta['versi_sklearn']}"
)

with st.expander('Tentang model ini'):
    st.write(
        'Model memperkirakan apakah seorang siswa akan menyelesaikan '
        'test preparation course. Model dilatih pada dataset StudentsPerformance.'
    )

    if 'metrik_uji' in meta:
        st.write('Kinerja pada data uji:', meta['metrik_uji'])

    st.warning(
        'Keluaran model adalah dugaan statistik, bukan kepastian, dan tidak '
        'boleh dipakai sebagai dasar tunggal keputusan terhadap siswa.'
    )

# Form input
st.sidebar.header('Masukkan data siswa')
isian = {}

for kolom in meta['fitur_numerik']:
    bawah, atas = meta['rentang_numerik'][kolom]
    bulat = float(bawah).is_integer() and float(atas).is_integer()

    if bulat:
        isian[kolom] = st.sidebar.number_input(
            kolom,
            min_value=int(bawah),
            max_value=int(atas),
            value=int((bawah + atas) // 2),
            step=1,
        )
    else:
        isian[kolom] = st.sidebar.number_input(
            kolom,
            min_value=float(bawah),
            max_value=float(atas),
            value=float((bawah + atas) / 2),
            step=0.01,
            format='%.3f',
        )

for kolom in meta['fitur_kategorik']:
    isian[kolom] = st.sidebar.selectbox(
        kolom,
        meta['nilai_kategorik'][kolom],
    )

# Urutan kolom harus sama persis seperti saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]

st.subheader('Data yang akan diprediksi')
st.dataframe(baris, use_container_width=True)

if st.button('Prediksi', type='primary'):
    hasil = str(model.predict(baris)[0])

    if hasil == 'completed':
        st.success(
            'Hasil prediksi: **completed** — siswa diperkirakan '
            'menyelesaikan kursus persiapan.'
        )
    else:
        st.info(
            'Hasil prediksi: **none** — siswa diperkirakan '
            'tidak mengikuti kursus persiapan.'
        )

    if hasattr(model, 'predict_proba'):
        peluang = model.predict_proba(baris)[0]

        tabel = pd.DataFrame(
            {
                'Kelas': model.classes_.astype(str),
                'Peluang': peluang.round(4),
            }
        ).set_index('Kelas')

        st.subheader('Peluang tiap kelas')
        st.bar_chart(tabel)

# Uji lima baris dari Colab
st.divider()
st.subheader('Uji banyak baris sekaligus')

st.write(
    'Unggah `lima_baris_uji.csv` untuk memeriksa bahwa prediksi '
    'aplikasi sama dengan prediksi Colab.'
)

berkas = st.file_uploader('Berkas CSV', type='csv')

if berkas is not None:
    data = pd.read_csv(berkas)

    kurang = [
        kolom
        for kolom in meta['kolom_input']
        if kolom not in data.columns
    ]

    if kurang:
        st.error(f'Kolom berikut tidak ada di berkas: {kurang}')
    else:
        siap = data[meta['kolom_input']]
        data['y_prediksi_aplikasi'] = model.predict(siap)

        st.dataframe(data, use_container_width=True)

        if 'y_prediksi_colab' in data.columns:
            cocok = (
                data['y_prediksi_colab']
                == data['y_prediksi_aplikasi']
            ).all()

            if cocok:
                st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
            else:
                st.error(
                    'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                    'dan apakah model yang digunakan sudah versi terbaru.'
                )