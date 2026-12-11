"""Tab 'Evaluasi Model' - membaca hasil_evaluasi.json yang dibuat evaluasi.py."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

JSON_PATH = Path(__file__).resolve().parent / "hasil_evaluasi.json"
GEL = ["Tenang", "Sedang", "Tinggi"]


def render():
    if not JSON_PATH.exists():
        st.info("Belum ada hasil evaluasi. Jalankan `python evaluasi.py` sekali di folder proyek, "
                "lalu muat ulang halaman ini.")
        return
    h = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    m = h["meta"]
    st.caption(f"Data: {m['file']} · latih {m['n_latih']} · uji {m['n_uji']} "
               f"(Kritis: {m['n_kritis_uji']}) · seed {m['seed']} · dibuat {m['tanggal']}")

    st.markdown("##### 1. Perbandingan model & skema keselamatan (data uji)")
    st.dataframe(pd.DataFrame(h["skema"]).rename(columns={
        "model": "Model", "skema": "Skema", "akurasi": "Akurasi (%)", "recall_kritis": "Recall Kritis (%)",
        "presisi_kritis": "Presisi Kritis (%)", "f1_macro": "F1-Macro (%)", "kritis_terlewat": "Kritis terlewat",
        "kritis_jadi_stabil": "Kritis→Stabil", "over_triage": "Over-triage"}), hide_index=True, use_container_width=True)
    st.caption("*Kritis terlewat* = pasien aktual Kritis yang tidak ditetapkan Kritis (under-triage). "
               "*Over-triage* = pasien non-Kritis yang ditetapkan Kritis (konsekuensinya: speedboat darurat terpakai).")

    if h["cv"]:
        st.markdown("##### 2. Validasi silang berulang (5-fold × 3)")
        st.dataframe(pd.DataFrame(h["cv"]).rename(columns={
            "model": "Model", "akurasi": "Akurasi (%)", "f1_macro": "F1-Macro (%)",
            "recall_kritis": "Recall Kritis (%)"}), hide_index=True, use_container_width=True)
        st.caption("Nilai rata-rata ± simpangan baku. Jika selisih antarmodel lebih kecil dari simpangan bakunya, "
                   "jangan klaim satu model unggul secara meyakinkan.")

    st.markdown("##### 3. Memilih ambang eskalasi P(Kritis)")
    model_sw = st.selectbox("Model", ["Balanced", "Default"], key="sweep_model")
    sw = pd.DataFrame([r for r in h["sweep"] if r["model"] == model_sw])
    c1, c2 = st.columns(2)
    c1.line_chart(sw.set_index("ambang")[["recall_kritis"]], y_label="Recall Kritis (%)", x_label="Ambang P(Kritis)")
    c2.line_chart(sw.set_index("ambang")[["over_triage"]], y_label="Over-triage (pasien)", x_label="Ambang P(Kritis)")
    st.dataframe(sw[["ambang", "recall_kritis", "kritis_terlewat", "over_triage", "akurasi"]].rename(columns={
        "ambang": "Ambang", "recall_kritis": "Recall Kritis (%)", "kritis_terlewat": "Kritis terlewat",
        "over_triage": "Over-triage", "akurasi": "Akurasi (%)"}), hide_index=True, use_container_width=True)

    st.markdown("##### 4. Biaya waktu akibat under-triage")
    bw = pd.DataFrame(h["biaya_waktu"])
    model_bw = st.selectbox("Model", ["Balanced", "Default"], key="bw_model")
    sub = bw[bw["model"] == model_bw]
    tab = sub.pivot(index="skema", columns="gelombang", values="rata_semua_kritis")[GEL]
    st.write("**Rata-rata tambahan waktu evakuasi per pasien Kritis (menit)**, termasuk yang sudah tepat:")
    st.dataframe(tab, use_container_width=True)
    tab2 = sub.pivot(index="skema", columns="gelombang", values="rata_kritis_terlewat")[GEL]
    st.write("**Khusus pasien Kritis yang terlewat (menit)**:")
    st.dataframe(tab2, use_container_width=True)
    st.caption("Dihitung dari selisih waktu UCS antara armada yang seharusnya (Kritis) dan armada akibat status "
               "yang ditetapkan, dirata-ratakan antar-Puskesmas.")

    with st.expander("Confusion matrix (data uji, tanpa eskalasi)"):
        for nm, cm in h["confusion"].items():
            st.write(f"**{nm}**")
            st.dataframe(pd.DataFrame(cm, index=["Aktual Kritis", "Aktual Gawat", "Aktual Stabil"],
                                      columns=["Prediksi Kritis", "Prediksi Gawat", "Prediksi Stabil"]))
    with st.expander("Waktu tempuh UCS per Puskesmas, gelombang & status (menit)"):
        st.dataframe(pd.DataFrame(h["waktu_ucs"]), hide_index=True, use_container_width=True)
