"""Aturan keselamatan klinis & penjelasan (SHAP) untuk sistem triase Kabaena-Bombana.

Dipakai oleh app.py. Tidak mengubah engine.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from catboost import Pool

# Nilai ambang red-flag mengacu pada kriteria skor 3 (merah) NEWS2 (Royal College of
# Physicians, 2017). Verifikasi ulang ke pedoman asli sebelum dikutip di laporan.
def cek_red_flags(v):
    """v: dict berisi RR, Saturation, SBP, HR, Mental, BT. Mengembalikan daftar alasan (list[str])."""
    flags = []
    if v['Saturation'] <= 91:
        flags.append(f"Saturasi O₂ rendah ({v['Saturation']}%, ambang ≤ 91%)")
    if v['SBP'] <= 90:
        flags.append(f"Tekanan darah sistolik rendah ({v['SBP']} mmHg, ambang ≤ 90)")
    if v['RR'] >= 25 or v['RR'] <= 8:
        flags.append(f"Laju napas abnormal ({v['RR']} x/menit, ambang ≤ 8 atau ≥ 25)")
    if v['HR'] >= 131 or v['HR'] <= 40:
        flags.append(f"Denyut nadi ekstrem ({v['HR']} bpm, ambang ≤ 40 atau ≥ 131)")
    if v['Mental'] >= 2:
        flags.append("Kesadaran menurun (tidak sepenuhnya sadar)")
    if v['BT'] <= 35.0:
        flags.append(f"Hipotermia ({v['BT']} °C, ambang ≤ 35,0)")
    return flags


def tentukan_status_akhir(pred_idx, proba, vitals, ambang_kritis=0.30, aktifkan_redflag=True):
    """Menggabungkan prediksi model dengan aturan keselamatan.
    Aturan hanya boleh MENAIKKAN status ke Kritis (tidak pernah menurunkan).
    Mengembalikan (status_akhir_idx, daftar_alasan)."""
    final, alasan = pred_idx, []
    if pred_idx != 0 and proba[0] >= ambang_kritis:
        final = 0
        alasan.append(f"Probabilitas Kritis {proba[0]*100:.1f}% ≥ ambang eskalasi {ambang_kritis*100:.0f}%")
    if aktifkan_redflag:
        flags = cek_red_flags(vitals)
        if flags and final != 0:
            final = 0
        alasan.extend(flags)
    return final, alasan


def kontribusi_shap(model, input_df, kelas_idx):
    """SHAP per fitur (nilai log-odds) untuk satu kelas, diagregasi dari OHE ke fitur asli."""
    prep, clf = model.named_steps['prep'], model.named_steps['clf']
    fitur_num = list(prep.transformers_[0][2])
    fitur_cat = list(prep.transformers_[1][2])
    ohe = prep.named_transformers_['cat'].named_steps['ohe']
    nama = fitur_num + list(ohe.get_feature_names_out(fitur_cat))

    Xt = prep.transform(input_df)
    sv = np.asarray(clf.get_feature_importance(Pool(Xt), type='ShapValues'))
    kontrib = sv[0, kelas_idx, :-1]          # (n_sampel, n_kelas, n_fitur+1) -> buang kolom bias

    agg = {}
    for n, c in zip(nama, kontrib):
        asal = next((f for f in fitur_cat if n.startswith(f + '_')), n)
        agg[asal] = agg.get(asal, 0.0) + float(c)
    return agg


def plot_shap(agg, nilai_input, nama_kelas, top_n=6):
    items = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n][::-1]
    labels = [f"{k} = {nilai_input.get(k, '')}" for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(6, 3 + 0.2 * top_n))
    ax.barh(labels, vals, color=['#e63946' if v > 0 else '#2d6a4f' for v in vals], edgecolor='black')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f"Faktor pendorong prediksi: {nama_kelas}", fontsize=10, fontweight='bold')
    ax.set_xlabel("Kontribusi SHAP (merah = mendorong ke kelas ini, hijau = menjauhkan)")
    plt.tight_layout()
    return fig
