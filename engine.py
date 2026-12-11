import heapq
import warnings
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent


def load_models_and_graph():
    """Memuat dataset, melatih model CatBoost (Default & Balanced), dan membangun graf rujukan."""
    triage_path = BASE_DIR / '1_dataset_triase_medis.csv'
    try:
        df_triage = pd.read_csv(triage_path, sep=None, engine='python', encoding='utf-8')
    except Exception:
        df_triage = pd.read_csv(triage_path, sep=None, engine='python', encoding='latin1')

    target_col = 'KTAS_expert' if 'KTAS_expert' in df_triage.columns else [c for c in df_triage.columns if 'KTAS' in c][0]
    fitur_num = [c for c in ['Age', 'NRS_pain', 'SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation'] if c in df_triage.columns]
    fitur_cat = [c for c in ['Sex', 'Arrival mode', 'Injury', 'Mental', 'Pain'] if c in df_triage.columns]
    fitur = fitur_num + fitur_cat

    df_clean = df_triage[fitur + [target_col]].copy()
    for col in df_clean.columns:
        df_clean[col] = df_clean[col].astype(str).str.replace(',', '.').str.strip()
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    df_clean = df_clean.dropna(subset=[target_col])
    df_clean['Label_Triase'] = df_clean[target_col].apply(lambda x: 0 if x <= 2 else (1 if x == 3 else 2))

    X = df_clean[fitur]
    y = df_clean['Label_Triase']
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = ColumnTransformer(transformers=[
        ('num', SimpleImputer(strategy='median'), fitur_num),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), fitur_cat)
    ])

    pipe_cb_def = Pipeline([
        ('prep', preprocessor),
        ('clf', CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6, random_seed=42, verbose=0))
    ])
    pipe_cb_bal = Pipeline([
        ('prep', preprocessor),
        ('clf', CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6,
                                   auto_class_weights='Balanced', random_seed=42, verbose=0))
    ])

    pipe_cb_def.fit(X_train, y_train)
    pipe_cb_bal.fit(X_train, y_train)

    # Dataset Rute
    df_rute = pd.read_csv(BASE_DIR / '2_dataset_rute_kabaena_bombana.csv', sep=None, engine='python')
    df_rute.columns = df_rute.columns.str.strip()
    kolom_angka = ['Jarak_KM', 'Waktu_Normal_Menit', 'Waktu_Darurat_Menit',
                   'Faktor_Gelombang_Tenang', 'Faktor_Gelombang_Sedang', 'Faktor_Gelombang_Tinggi']
    for k in kolom_angka:
        df_rute[k] = pd.to_numeric(df_rute[k].astype(str).str.replace(',', '.').str.strip(), errors='coerce')

    df_rute.loc[df_rute['Node_Asal'] == 'Puskesmas Kabaena Timur', 'Jarak_KM'] = 0.75
    df_rute.loc[(df_rute['Node_Asal'] == 'Pelabuhan Bambaea') & (df_rute['Node_Tujuan'] == 'RSUD Kab. Bombana'), 'Jarak_KM'] = 43.2
    mask_laut_nan = (df_rute['Moda'] == 'Laut') & (df_rute['Jarak_KM'].isna())
    df_rute.loc[mask_laut_nan, 'Jarak_KM'] = (df_rute.loc[mask_laut_nan, 'Waktu_Normal_Menit'] / 60.0 * 20.0).round(2)

    # Dataset Koordinat
    df_node = pd.read_csv(BASE_DIR / '3_koordinat_node_kabaena.csv', sep=None, engine='python')
    df_node.columns = df_node.columns.str.strip()

    base_graf = {}
    for _, row in df_rute.iterrows():
        u = str(row['Node_Asal']).strip()
        base_graf.setdefault(u, []).append({
            'tujuan': str(row['Node_Tujuan']).strip(),
            'moda': str(row['Moda']).strip(),
            'jarak': float(row['Jarak_KM']),
            'waktu_normal': float(row['Waktu_Normal_Menit']),
            'waktu_darurat': float(row['Waktu_Darurat_Menit']),
            'gelombang': {
                'Tenang': float(row['Faktor_Gelombang_Tenang']),
                'Sedang': float(row['Faktor_Gelombang_Sedang']),
                'Tinggi': float(row['Faktor_Gelombang_Tinggi']),
            }
        })

    return pipe_cb_def, pipe_cb_bal, fitur, base_graf, df_rute, df_node


def ucs_evakuasi(base_graf, asal, tujuan, status_triase, kondisi_gelombang):
    """Pencarian rute tercepat menggunakan Uniform Cost Search (UCS)."""
    counter = 0
    pq = [(0.0, counter, asal, [asal], 0.0)]
    visited = set()

    while pq:
        cost, _, node, path, dist = heapq.heappop(pq)
        if node == tujuan:
            return round(cost, 1), round(dist, 2), path
        if node in visited:
            continue
        visited.add(node)

        for edge in base_graf.get(node, []):
            neighbor = edge['tujuan']
            if neighbor not in visited:
                if edge['moda'] == 'Laut':
                    if status_triase == 'Kritis':
                        waktu_dasar = edge['waktu_darurat']
                    elif status_triase == 'Gawat':
                        waktu_dasar = edge['waktu_normal'] * (20.0 / 30.0)
                    else:
                        waktu_dasar = edge['waktu_normal']
                    bobot = waktu_dasar * edge['gelombang'][kondisi_gelombang]
                else:
                    bobot = edge['waktu_normal']
                counter += 1
                heapq.heappush(pq, (cost + bobot, counter, neighbor, path + [neighbor], dist + edge['jarak']))
    return None, None, []


def plot_peta_rute(df_rute, df_node, path_terpilih):
    """Menggambar peta graf jaringan rujukan dengan sorotan rute optimal UCS."""
    pos = {row['Nama_Node']: (row['Longitude'], row['Latitude']) for _, row in df_node.iterrows()}
    edge_terpilih = set(zip(path_terpilih[:-1], path_terpilih[1:]))

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    for _, row in df_rute.iterrows():
        u, v = str(row['Node_Asal']).strip(), str(row['Node_Tujuan']).strip()
        if u in pos and v in pos:
            xs, ys = [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]]
            if (u, v) in edge_terpilih:
                ax.plot(xs, ys, color='#e63946', linestyle='-', linewidth=3.5, zorder=4,
                        label='Rute Optimal UCS' if 'Rute Optimal UCS' not in ax.get_legend_handles_labels()[1] else "")
            elif str(row['Moda']).strip() == 'Laut':
                ax.plot(xs, ys, color='#94a3b8', linestyle='--', linewidth=1.3, alpha=0.6)
            else:
                ax.plot(xs, ys, color='#cbd5e1', linestyle='-', linewidth=1.5, alpha=0.7)

    warna_tipe = {'Puskesmas': '#e63946', 'Pelabuhan': '#f4a261', 'Rumah Sakit Rujukan': '#1d3557'}
    marker_tipe = {'Puskesmas': 'o', 'Pelabuhan': 's', 'Rumah Sakit Rujukan': '*'}
    ukuran_tipe = {'Puskesmas': 90, 'Pelabuhan': 90, 'Rumah Sakit Rujukan': 260}

    for tipe in warna_tipe:
        sub = df_node[df_node['Tipe_Lokasi'] == tipe]
        ax.scatter(sub['Longitude'], sub['Latitude'], c=warna_tipe[tipe], marker=marker_tipe[tipe],
                   s=ukuran_tipe[tipe], zorder=5, label=tipe, edgecolors='black', linewidths=0.8)

    for _, row in df_node.iterrows():
        offset = (5, -13) if row['Nama_Node'] == 'Pelabuhan Dongkala' else (5, 5)
        ax.annotate(row['Nama_Node'], (row['Longitude'], row['Latitude']),
                    textcoords="offset points", xytext=offset, fontsize=7.5, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.9))

    ax.set_title("Visualisasi Rute Evakuasi Optimal (UCS)", fontsize=11, fontweight='bold', color='#0f172a')
    ax.set_xlabel("Longitude", fontsize=8.5)
    ax.set_ylabel("Latitude", fontsize=8.5)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper left', fontsize=7.5, frameon=True)
    plt.tight_layout()
    return fig