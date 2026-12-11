from pathlib import Path
import pandas as pd
import streamlit as st
from engine import load_models_and_graph, ucs_evakuasi, plot_peta_rute
from safety import tentukan_status_akhir, kontribusi_shap, plot_shap
import tab_evaluasi

ICON_PATH = Path(__file__).resolve().parent / "ambulance.png"

st.set_page_config(
    page_title="Sistem Triase & Evakuasi Kabaena–Bombana",
    page_icon=str(ICON_PATH),
    layout="wide",
    initial_sidebar_state="expanded"
)
# Muat file CSS eksternal
css_path = Path(__file__).resolve().parent / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def init_system():
    return load_models_and_graph()


# Header Banner
st.markdown("""
<div class="hero-banner">
    <h1>🚑 Sistem Triase Evakuasi Medis & Navigasi Rujukan Laut</h1>
    <p>Kepulauan Kabaena → RSUD Kabupaten Bombana &nbsp;|&nbsp; CatBoost Classifier + Uniform Cost Search (UCS)</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Memuat model Machine Learning & graf rujukan..."):
    pipe_cb_def, pipe_cb_bal, fitur, BASE_GRAF, df_rute, df_node = init_system()

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Sistem")
    pilihan_model = st.radio(
        "Model Klasifikasi",
        ["CatBoost (Balanced)", "CatBoost (Default)"],
        help="CatBoost Balanced direkomendasikan karena memiliki Recall kelas Kritis lebih tinggi (57,14%)."
    )
    puskesmas_asal = st.selectbox(
        "Puskesmas Asal (Pulau Kabaena)",
        ["Puskesmas Kabaena Timur", "Puskesmas Kabaena Tengah", "Puskesmas Kabaena Barat", "Puskesmas Kabaena Selatan"]
    )
    kondisi_gelombang = st.select_slider(
        "Kondisi Gelombang (BMKG)",
        options=["Tenang", "Sedang", "Tinggi"],
        value="Tenang"
    )

    st.divider()
    st.markdown("### 🩺 Aturan Keselamatan")
    aktifkan_eskalasi = st.toggle("Eskalasi otomatis ke Kritis", value=True,
        help="Mencegah under-triage: status dinaikkan ke Kritis bila probabilitas Kritis tinggi "
             "atau ada tanda vital berbahaya. Aturan hanya menaikkan status, tidak pernah menurunkan.")
    ambang_kritis = st.slider("Ambang P(Kritis) untuk eskalasi (%)", 10, 60, 30, step=5,
        disabled=not aktifkan_eskalasi,
        help="Tentukan nilai ini dari data uji (trade-off recall Kritis vs over-triage).") / 100
    aktifkan_redflag = st.toggle("Red-flag tanda vital (acuan NEWS2)", value=True, disabled=not aktifkan_eskalasi)

    st.divider()
    st.markdown("### 🛡️ Etika & SDGs")
    st.caption(
        "• **SDG 3:** *Good Health and Well-being*\n"
        "• **Human-in-the-Loop:** Keputusan klinis akhir tetap pada tenaga medis.\n"
        "• **Privasi:** Data anonim sesuai UU No. 27 Tahun 2022 (PDP)."
    )

# Layout Utama
tab_utama, tab_eval = st.tabs(["🚑 Triase & Rute", "📈 Evaluasi Model"])

with tab_eval:
    tab_evaluasi.render()

with tab_utama:
    col_kiri, col_kanan = st.columns([1.05, 1.15], gap="large")

    with col_kiri:
        st.markdown("#### 📋 Input Data Klinis & Tanda Vital Pasien")
        with st.container(border=True):
            st.caption("**Profil & Kedatangan Pasien**")
            r1a, r1b, r1c = st.columns(3)
            age = r1a.number_input("Usia (Tahun)", min_value=0, max_value=120, value=58)
            sex = r1b.selectbox("Jenis Kelamin", [1, 2], format_func=lambda x: "Perempuan" if x == 1 else "Laki-laki")
            # PERIKSA codebook dataset KTAS sebelum menamai kode ini (jangan asumsikan 3 = Ambulans).
            arrival_mode = r1c.selectbox("Cara Datang (kode dataset)", [1, 2, 3, 4, 5, 6, 7], index=2,
                                         help="Kode 1–7 sesuai codebook dataset KTAS.")

            r2a, r2b, r2c = st.columns(3)
            injury = r2a.selectbox("Riwayat Cedera", [1, 2], format_func=lambda x: "Tidak" if x == 1 else "Ya")
            mental = r2b.selectbox("Kesadaran", [1, 2, 3, 4],
                                   format_func=lambda x: {1: "1 - Sadar", 2: "2 - Verbal", 3: "3 - Nyeri", 4: "4 - Tidak Respon"}[x])
            pain = r2c.selectbox("Keluhan Nyeri", [0, 1], index=1, format_func=lambda x: "Tidak" if x == 0 else "Ya")

            st.divider()
            st.caption("**Tanda Vital (Vital Signs)**")
            r3a, r3b = st.columns(2)
            nrs_pain = r3a.slider("Skala Nyeri (NRS 0–10)", 0, 10, 7)
            saturation = r3b.slider("Saturasi Oksigen (%)", 70, 100, 94)

            r4a, r4b, r4c = st.columns(3)
            sbp = r4a.number_input("SBP (mmHg)", 40, 260, 150)
            dbp = r4b.number_input("DBP (mmHg)", 20, 160, 95)
            hr = r4c.number_input("HR (bpm)", 20, 220, 110)

            r5a, r5b = st.columns(2)
            rr = r5a.number_input("RR (napas/menit)", 5, 60, 24)
            bt = r5b.number_input("Suhu Tubuh (°C)", 32.0, 43.0, 37.8, step=0.1)

            st.caption("🔄 Hasil diperbarui otomatis setiap input diubah.")

    with col_kanan:
        st.markdown("#### 📊 Hasil Rekomendasi Sistem")

        input_dict = {
            'Age': age, 'NRS_pain': nrs_pain, 'SBP': sbp, 'DBP': dbp,
            'HR': hr, 'RR': rr, 'BT': bt, 'Saturation': saturation,
            'Sex': sex, 'Arrival mode': arrival_mode, 'Injury': injury,
            'Mental': mental, 'Pain': pain
        }
        input_df = pd.DataFrame([{k: input_dict[k] for k in fitur}])

        model = pipe_cb_bal if pilihan_model == "CatBoost (Balanced)" else pipe_cb_def
        pred_model = int(model.predict(input_df).flatten()[0])
        proba = model.predict_proba(input_df)[0]

        # Gabungkan prediksi model dengan aturan keselamatan (hanya menaikkan ke Kritis)
        if aktifkan_eskalasi:
            pred_idx, alasan_eskalasi = tentukan_status_akhir(
                pred_model, proba, input_dict, ambang_kritis, aktifkan_redflag)
        else:
            pred_idx, alasan_eskalasi = pred_model, []
        dieskalasi = pred_idx != pred_model

        label_map = {
            0: ("Kritis (Merah)", "Kritis", "status-kritis", "🔴"),
            1: ("Gawat (Kuning)", "Gawat", "status-gawat", "🟡"),
            2: ("Stabil (Hijau)", "Stabil", "status-stabil", "🟢")
        }
        status_lengkap, status_singkat, css_cls, ikon = label_map[pred_idx]

        armada_map = {
            'Kritis': 'Speedboat Darurat (45 km/jam)',
            'Gawat': 'Kapal Cepat Prioritas (30 km/jam)',
            'Stabil': 'Kapal Reguler (20 km/jam)'
        }

        waktu, jarak, path_list = ucs_evakuasi(BASE_GRAF, puskesmas_asal, 'RSUD Kab. Bombana', status_singkat, kondisi_gelombang)

        with st.container(border=True):
            st.markdown(f"""
            <div class="status-box {css_cls}">
                <span>{ikon} Status Triase: {status_lengkap}</span>
                <span style="font-size:0.85rem; font-weight:500;">{pilihan_model}</span>
            </div>
            """, unsafe_allow_html=True)

            if dieskalasi:
                st.error(
                    f"🚨 **Status dieskalasi ke Kritis** (prediksi murni model: {label_map[pred_model][0]}). Alasan:\n\n"
                    + "\n".join(f"- {a}" for a in alasan_eskalasi)
                )
            elif alasan_eskalasi:
                st.warning("⚠️ Tanda vital berbahaya terdeteksi:\n\n" + "\n".join(f"- {a}" for a in alasan_eskalasi))

            st.caption("**Keyakinan Model (Probabilitas Kelas):**")
            pc1, pc2, pc3 = st.columns(3)
            pc1.write(f"🔴 Kritis: **{proba[0]*100:.1f}%**")
            pc1.progress(float(proba[0]))
            pc2.write(f"🟡 Gawat: **{proba[1]*100:.1f}%**")
            pc2.progress(float(proba[1]))
            pc3.write(f"🟢 Stabil: **{proba[2]*100:.1f}%**")
            pc3.progress(float(proba[2]))

            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-label">⏱️ Estimasi Waktu Tempuh</div>
                    <div class="metric-value">{waktu} menit</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">📍 Jarak Total (Darat–Laut)</div>
                    <div class="metric-value">{jarak} km</div>
                </div>
            </div>
            <div class="route-box">
                <strong>🚤 Armada Terpilih:</strong> {armada_map[status_singkat]}<br>
                <strong>🗺️ Rute Optimal UCS:</strong> {" &rarr; ".join(path_list)}
            </div>
            """, unsafe_allow_html=True)

            if kondisi_gelombang == 'Tinggi' and status_singkat in ('Kritis', 'Gawat'):
                st.warning(f"⚠️ **Peringatan Keselamatan Pelayaran:** Gelombang Tinggi! Keberangkatan {armada_map[status_singkat]} "
                           "wajib menunggu izin resmi Syahbandar/BMKG; waktu tempuh dapat jauh lebih lama.")

        # Penjelasan prediksi (SHAP) untuk model terpilih
        with st.expander("🔍 Mengapa model memprediksi ini? (penjelasan SHAP)"):
            kelas_pilih = st.selectbox(
                "Jelaskan untuk kelas", [0, 1, 2], index=pred_model,
                format_func=lambda k: label_map[k][0], key="kelas_shap")
            try:
                agg = kontribusi_shap(model, input_df, kelas_pilih)
                st.pyplot(plot_shap(agg, input_dict, label_map[kelas_pilih][0]), use_container_width=True)
                st.caption("Nilai SHAP dalam skala log-odds model. Batang merah mendorong prediksi ke kelas terpilih, "
                           "hijau menjauhkannya. Penjelasan ini untuk **prediksi model**, sebelum aturan eskalasi diterapkan.")
            except Exception as e:
                st.info(f"Penjelasan SHAP tidak tersedia untuk struktur model ini ({type(e).__name__}).")

        with st.container(border=True):
            fig_peta = plot_peta_rute(df_rute, df_node, path_list)
            st.pyplot(fig_peta, use_container_width=True)
