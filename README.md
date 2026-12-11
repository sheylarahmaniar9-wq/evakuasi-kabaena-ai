🚑 Sistem Triase Evakuasi Medis dan Navigasi Rujukan Laut Kepulauan Kabaena–Bombana

Proyek Final (UAS) Mata Kuliah Kecerdasan Buatan (EEA63032) — Semester III

Dosen Pengampu: Rizal Adi Saputra, S.T., M.Kom.

Mahasiswa: Sheyla Rahmaniar - E1E125101

Demo Aplikasi: [Tempel Link Streamlit Cloud Anda di sini setelah deploy]

📌 1. Latar Belakang & Analisis Masalah

Wilayah kepulauan seperti Pulau Kabaena, Kabupaten Bombana, Sulawesi Tenggara menghadapi tantangan geografis dalam evakuasi medis darurat menuju RSUD Kabupaten Bombana di daratan utama. Keterlambatan penentuan prioritas klinis (triase) dan pemilihan rute laut tanpa mempertimbangkan kondisi gelombang berisiko meningkatkan angka keterlambatan penanganan (under-triage).

Sistem ini mengintegrasikan Machine Learning untuk klasifikasi triase medis dan AI Klasik (Pencarian) untuk navigasi rute evakuasi darat–laut secara end-to-end.

🧠 2. Arsitektur & Komponen Sistem

Sistem ini memenuhi kelima komponen wajib Proyek Final Kecerdasan Buatan:

Analisis Masalah: Studi kasus rujukan medis dari 4 Puskesmas di Pulau Kabaena menuju RSUD Kabupaten Bombana.

Model Machine Learning (engine.py, tab_evaluasi.py):

Membandingkan CatBoost Classifier (Default & Balanced) dan Bagging Classifier.

Evaluasi menggunakan pembagian data latih/uji (80:20, stratified), 5-Fold Cross-Validation, Confusion Matrix, Precision, Recall, F1-Score, serta analisis under-triage.

Komponen AI Klasik (engine.py):

Uniform Cost Search (UCS) yang terhubung langsung dengan hasil prediksi triase untuk menentukan armada (Speedboat Darurat 45 km/jam, Kapal Cepat Prioritas 30 km/jam, atau Kapal Reguler 20 km/jam) dan rute tercepat berdasarkan faktor gelombang BMKG (Tenang, Sedang, Tinggi).

Etika, Keamanan Klinis, dan Keberlanjutan (safety.py):

Menerapkan prinsip Human-in-the-Loop, eskalasi keselamatan (red-flag tanda vital), dan penjelasan fitur (SHAP).

Mendukung SDG 3 (Good Health and Well-being) dan kepatuhan anonimisasi data sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (PDP).

Aplikasi Interaktif (app.py, style.css):

Antarmuka web berbasis Streamlit dengan visualisasi peta graf rute optimal UCS secara dinamis.

📂 3. Struktur Repositori

evakuasi-kabaena-ai/
├── .streamlit/
│   └── config.toml                   # Konfigurasi tema terang (Light Mode)
├── 1_dataset_triase_medis.csv        # Dataset klinis triase medis (anonim)
├── 2_dataset_rute_kabaena_bombana.csv# Dataset graf rute & bobot gelombang
├── 3_koordinat_node_kabaena.csv      # Koordinat geografis Puskesmas, Pelabuhan, RSUD
├── ambulance.png                     # Ikon aplikasi
├── app.py                            # Antarmuka utama Streamlit
├── engine.py                         # Pipeline ML (CatBoost) & algoritma UCS
├── safety.py                         # Aturan keselamatan (NEWS2) & SHAP
├── tab_evaluasi.py                   # Tab evaluasi model & metrik performa
├── style.css                         # Styling antarmuka dashboard
├── requirements.txt                  # Daftar pustaka Python
└── README.md                         # Dokumentasi proyek & Pernyataan Penggunaan AI


📊 4. Sumber Data & Privasi

Dataset Triase Medis (1_dataset_triase_medis.csv): Dataset publik rekam triase IGD berbasis skala KTAS (Korean Triage and Acuity Scale) yang telah dianonimkan sepenuhnya (tidak memuat nama, NIK, atau identitas pribadi pasien) sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.

Dataset Rute & Koordinat (2_dataset_rute_kabaena_bombana.csv & 3_koordinat_node_kabaena.csv): Data spasial jarak darat–laut, waktu tempuh moda transportasi, dan faktor penalti gelombang wilayah Kepulauan Kabaena–Bombana.

💻 5. Cara Menjalankan Secara Lokal

Pastikan Python 3.9+ telah terpasang.

Instal seluruh dependensi:

pip install -r requirements.txt


Jalankan aplikasi Streamlit:

streamlit run app.py


Buka browser pada alamat http://localhost:8501.

🤖 6. Pernyataan Penggunaan AI (AI Usage Statement)

Sesuai ketentuan integritas akademik Panduan Proyek Final Kecerdasan Buatan, berikut pernyataan penggunaan alat AI dalam pengerjaan proyek ini:

Alat yang Digunakan: Google Gemini.

Bagian yang Dibantu:

Diskusi perancangan arsitektur integrasi Machine Learning (CatBoost/Bagging) dengan Uniform Cost Search (UCS).

Debugging kode Python, pemisahan modul Streamlit (app.py, engine.py, style.css), dan perbaikan tata letak antarmuka.

Penyuntingan bahasa, struktur draf paper, dan dokumentasi README.md.

Cara Memeriksa dan Memverifikasi Hasil:

Seluruh eksperimen pemodelan, 5-Fold Cross-Validation, Confusion Matrix, dan perhitungan rute UCS dijalankan dan diverifikasi ulang secara langsung di Google Colab dan VS Code lokal.

Seluruh angka performa pada draf paper dan poster dicocokkan langsung dengan keluaran aktual kode program.

Aplikasi diuji coba secara mandiri menggunakan berbagai skenario masukan tanda vital pasien dan kondisi gelombang laut untuk memastikan logika triase dan pencarian rute bekerja akurat.